"""
Reward pipeline for mRNA CDS RL training.

All reward-related logic lives here: signal extraction (naturalness, MFE,
CAI, RND curiosity) and delta tracking.  Reward combination and normalisation
are intentionally absent:

  - Combination (weighting) and PopArt normalisation happen in the trainer
    (main process) via ``PopArtMultiHead`` so that a single normalizer sees
    rewards from all SubprocVecEnv workers.
  - ``RewardPipeline.step()`` returns a pre-normalisation weighted sum as a
    placeholder reward; the trainer overwrites rollout buffer rewards after
    GAE with PopArt-normalised per-head returns.

To add a new reward signal, edit *this file only*:
  1. (Optional) Add a field to ``StepSignals`` for the new raw value.
  2. Compute the signal in ``RewardPipeline.step()``.
  3. Add a ``RewardComponent`` subclass.
  4. Wire it into ``build_default_composer()`` / ``build_default_pipeline()``.
  5. Add the new component key to ``REWARD_KEYS`` in the training script.
"""
from __future__ import annotations

import copy
import math
import re
import subprocess
import time
from functools import lru_cache
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import RNA  # ViennaRNA


# ---------------------------------------------------------------------------
# Codon / amino-acid tables (kept here so reward.py is self-contained)
# ---------------------------------------------------------------------------

CODON_SPACE: Dict[str, str] = {
    'AAA': 'K', 'AAC': 'N', 'AAG': 'K', 'AAT': 'N',
    'ACA': 'T', 'ACC': 'T', 'ACG': 'T', 'ACT': 'T',
    'AGA': 'R', 'AGC': 'S', 'AGG': 'R', 'AGT': 'S',
    'ATA': 'I', 'ATC': 'I', 'ATG': 'M', 'ATT': 'I',
    'CAA': 'Q', 'CAC': 'H', 'CAG': 'Q', 'CAT': 'H',
    'CCA': 'P', 'CCC': 'P', 'CCG': 'P', 'CCT': 'P',
    'CGA': 'R', 'CGC': 'R', 'CGG': 'R', 'CGT': 'R',
    'CTA': 'L', 'CTC': 'L', 'CTG': 'L', 'CTT': 'L',
    'GAA': 'E', 'GAC': 'D', 'GAG': 'E', 'GAT': 'D',
    'GCA': 'A', 'GCC': 'A', 'GCG': 'A', 'GCT': 'A',
    'GGA': 'G', 'GGC': 'G', 'GGG': 'G', 'GGT': 'G',
    'GTA': 'V', 'GTC': 'V', 'GTG': 'V', 'GTT': 'V',
    'TAA': '*', 'TAC': 'Y', 'TAG': '*', 'TAT': 'Y',
    'TCA': 'S', 'TCC': 'S', 'TCG': 'S', 'TCT': 'S',
    'TGA': '*', 'TGC': 'C', 'TGG': 'W', 'TGT': 'C',
    'TTA': 'L', 'TTC': 'F', 'TTG': 'L', 'TTT': 'F',
}

HUMAN_CODON_FREQ: Dict[str, float] = {
    "GCC": 0.3720630002581978, "GCT": 0.27442120664428954, "GCA": 0.2334538256304329, "GCG": 0.12006196746707978,
    "TGC": 0.5973460291734197, "TGT": 0.4026539708265802, "GAC": 0.5321888412017167, "GAT": 0.4678111587982833,
    "GAG": 0.5637437232657616, "GAA": 0.43625627673423845, "TTC": 0.5575527426160337, "TTT": 0.44244725738396623,
    "GGC": 0.32247660579631143, "GGA": 0.28595439265921685, "GGG": 0.23285182156809303, "GGT": 0.15871717997637866,
    "CAC": 0.5575461454940283, "CAT": 0.44245385450597174, "ATC": 0.46415209589982437, "ATT": 0.35664656028098035,
    "ATA": 0.17920134381919522, "AAG": 0.5716218828532766, "AAA": 0.42837811714672336, "CTG": 0.38356329457130806,
    "CTC": 0.20187383262035308, "CTT": 0.13613906127613423, "TTG": 0.13113815749834307, "CTA": 0.07465204555040067,
    "TTA": 0.07263360848346087, "ATG": 1.0, "AAC": 0.543927774002524, "AAT": 0.456072225997476,
    "CCC": 0.30426991603522424, "CCA": 0.2897296743805038, "CCT": 0.28179397911120213, "CCG": 0.12420643047306984,
    "CAG": 0.7205791532285734, "CAA": 0.2794208467714266, "AGA": 0.25300672524667417, "AGG": 0.24441608168474793,
    "CGG": 0.17205831819743753, "CGC": 0.15806784153944334, "CGA": 0.10107505768003534, "CGT": 0.07137597565166168,
    "AGC": 0.23701087838934892, "TCC": 0.222763435622666, "TCT": 0.18339016074037992, "TCA": 0.15002435460301997,
    "AGT": 0.14340802078259457, "TCG": 0.06340314986199058, "ACC": 0.36089385474860336, "ACA": 0.27783985102420855,
    "ACT": 0.24630664183736808, "ACG": 0.11495965238981999, "GTG": 0.4527961834084283, "GTC": 0.24272462231645905,
    "GTT": 0.18192419825072886, "GTA": 0.12255499602438379, "TGG": 1.0, "TAC": 0.5541053630754628, "TAT": 0.44589463692453724,
}


# ---------------------------------------------------------------------------
# CAI calculator
# ---------------------------------------------------------------------------

class CodonAdaptationIndex:
    """CAI via Sharp & Li (1987): w(c) = f(c) / max_{syn}(f), geometric mean."""

    def __init__(self, codon_freqs: Dict[str, float], codon_space: Dict[str, str], pseudocount: float = 0.0):
        self.codon_space = codon_space
        self.codon_freqs = {k.upper(): float(v) for k, v in codon_freqs.items()}
        self.w_table = self._build_relative_adaptiveness(pseudocount)

    def _build_relative_adaptiveness(self, pseudocount: float) -> Dict[str, float]:
        aa_max: Dict[str, float] = {}
        for codon, aa in self.codon_space.items():
            if aa == "*":
                continue
            f = self.codon_freqs.get(codon, 0.0) + pseudocount
            aa_max[aa] = max(aa_max.get(aa, 0.0), f)
        w: Dict[str, float] = {}
        for codon, aa in self.codon_space.items():
            if aa == "*":
                continue
            denom = aa_max.get(aa, 0.0)
            f = self.codon_freqs.get(codon, 0.0) + pseudocount
            w[codon] = f / denom if denom > 0 else 0.0
        return w

    def calculate(self, sequence: str) -> Optional[float]:
        seq = sequence.upper()
        log_sum, L = 0.0, 0
        for i in range(0, len(seq) - 2, 3):
            codon = seq[i:i + 3]
            aa = CODON_SPACE.get(codon)
            if aa is None or aa == "*":
                continue
            w = self.w_table.get(codon, 0.0)
            if w <= 0.0:
                continue
            log_sum += math.log(w)
            L += 1
        return round(math.exp(log_sum / L), 4) if L > 0 else None


# ---------------------------------------------------------------------------
# MFE calculator
# ---------------------------------------------------------------------------

@lru_cache(maxsize=500000)
def _compute_mfe_cached(rna: str):
    """Cached MFE computation with larger cache for long sequences."""
    return RNA.fold(rna)


_LINEARFOLD_ENERGY_RE = re.compile(r"\((-?\d+(?:\.\d+)?)\)\s*$")
_DEFAULT_LINEARFOLD_BIN = (
    Path(__file__).resolve().parents[3] / "tools" / "LinearFold" / "bin" / "linearfold_v"
)


@lru_cache(maxsize=500000)
def _compute_linearfold_cached(rna: str, binary: str, beam_size: int):
    args = [
        binary,
        str(int(beam_size)),
        "0",  # sharpturn
        "0",  # verbose
        "0",  # eval
        "0",  # constraints
        "0",  # zuker suboptimal
        "5.0",  # delta
        "",  # SHAPE file
        "0",  # fasta
        "2",  # dangles
    ]
    proc = subprocess.run(
        args,
        input=rna + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("LinearFold produced no output")
    structure_line = lines[-1]
    match = _LINEARFOLD_ENERGY_RE.search(structure_line)
    if not match:
        raise RuntimeError(f"Could not parse LinearFold output: {structure_line!r}")
    ss = structure_line[: match.start()].strip()
    mfe = float(match.group(1))
    return ss, mfe


def compute_mfe(
    sequence: str,
    window_nt: int = 0,
    backend: str = "vienna",
    linearfold_binary: Optional[str] = None,
    linearfold_beam_size: int = 100,
):
    """Return (secondary_structure, mfe) for a DNA/RNA sequence.

    window_nt=0 preserves the original exact full-length MFE for the Vienna
    backend. window_nt>0 folds only the most recent suffix window for long
    sequences. backend="linearfold_v" uses LinearFold-V as an optional
    approximate backend with Vienna-style energy parameters.
    """
    if window_nt and window_nt > 0 and len(sequence) > window_nt:
        sequence = sequence[-int(window_nt):]
    rna = sequence.upper().replace("T", "U")
    backend = str(backend or "vienna").lower()
    if backend == "vienna":
        ss, mfe = _compute_mfe_cached(rna)
    elif backend in {"linearfold", "linearfold_v", "linear_v"}:
        binary = linearfold_binary or str(_DEFAULT_LINEARFOLD_BIN)
        ss, mfe = _compute_linearfold_cached(rna, str(binary), int(linearfold_beam_size))
    else:
        raise ValueError(f"Unsupported MFE backend: {backend!r}")
    return ss, float(round(mfe, 4))


# ---------------------------------------------------------------------------
# Naturalness scorer
# ---------------------------------------------------------------------------

def compute_naturalness(
    lm_model,
    prompt_ids: List[int],
    cds_token_ids: List[int],
    device: str,
    eps: float = 1e-8,
) -> float:
    """Geometric-mean per-token probability of *cds_token_ids* under the LM.

    The probability is conditioned on the prompt.  The first CDS token is
    predicted from the last prompt token, so the transition from prompt to
    CDS is included in the score.

    Parameters
    ----------
    lm_model       : CausalLM that returns logits.
    prompt_ids     : list of prompt token ids.
    cds_token_ids  : list of generated codon token ids (no EOS).
    device         : torch device string.
    eps            : numerical stability term.

    Returns
    -------
    float in (0, 1]
    """
    all_ids = list(prompt_ids) + list(cds_token_ids)
    input_ids = torch.tensor(all_ids, dtype=torch.long).unsqueeze(0).to(device)
    prompt_len = len(prompt_ids)

    if len(cds_token_ids) == 0:
        return 0.0

    # Cast input to match model weight dtype to avoid Linear dtype mismatch
    # when the model is pickled/unpickled across subprocesses (dtype may shift).
    _model_dtype = next(lm_model.parameters()).dtype
    _model_device = next(lm_model.parameters()).device
    input_ids = input_ids.to(_model_device)
    # inference_mode is slightly cheaper than no_grad (no version-counter bump).
    with torch.inference_mode():
        if _model_dtype in (torch.float16, torch.bfloat16):
            with torch.autocast(device_type=_model_device.type, dtype=_model_dtype):
                logits = lm_model(input_ids).logits[0]  # (L, vocab)
        else:
            logits = lm_model(input_ids).logits[0]  # (L, vocab)
    logits = logits.float()  # always compute softmax in float32

    # logits[i] predicts token[i+1].
    # We want to score CDS tokens starting at position prompt_len,
    # predicted by logits starting at position prompt_len - 1.
    # Include the prompt→CDS transition (logits[prompt_len - 2] predicts
    # token[prompt_len - 1], i.e. the last prompt token's prediction of the
    # first CDS token).
    pred_logits = logits[prompt_len - 2: -1]
    target_ids = input_ids[0, prompt_len - 1:]

    # log_softmax + gather avoids materializing the full probability tensor.
    # logaddexp(log(p), log(eps)) is exactly log(p + eps), preserving the
    # standard implementation's numerical-stability semantics.
    log_probs = F.log_softmax(pred_logits, dim=-1)
    target_log_probs = log_probs.gather(
        -1, target_ids.unsqueeze(-1)
    ).squeeze(-1)
    log_eps = target_log_probs.new_tensor(math.log(eps))
    log_ll = torch.logaddexp(target_log_probs, log_eps).sum()
    return float(torch.exp(log_ll / target_ids.size(0)).item())


# ---------------------------------------------------------------------------
# Step-level signal bundle (passed into every reward component)
# ---------------------------------------------------------------------------

@dataclass
class StepSignals:
    """All per-step biophysical signals available to reward components."""
    cds_seq: str
    mfe: float
    delta_mfe: float
    cai: Optional[float]
    delta_cai: float
    nature_score: float
    delta_nature: float
    curiosity_reward: float   # scalar, already detached from graph


# ---------------------------------------------------------------------------
# Reward component base class
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# RND intrinsic reward running normalizer
# ---------------------------------------------------------------------------



class RewardComponent(ABC):
    """A single reward signal term.  Subclass and implement ``compute``."""

    @abstractmethod
    def compute(self, signals: StepSignals) -> float:
        ...

    def __repr__(self) -> str:
        return self.__class__.__name__


# ---------------------------------------------------------------------------
# Built-in reward components
# ---------------------------------------------------------------------------

class NaturalnessReward(RewardComponent):
    """delta language-model naturalness score, scaled by 100.0 (empirically
    tuned) before any user-defined weight."""

    def __init__(self, scale: float = 100.0):
        self.scale = scale

    def compute(self, signals: StepSignals) -> float:
        return signals.delta_nature * self.scale

    def __repr__(self) -> str:
        return "naturalness"


class CAIReward(RewardComponent):
    """delta Codon Adaptation Index, scaled by 100.0 (empirically tuned)
    before any user-defined weight."""

    def __init__(self, scale: float = 100.0):
        self.scale = scale

    def compute(self, signals: StepSignals) -> float:
        return signals.delta_cai * self.scale

    def __repr__(self) -> str:
        return "cai"


class MFEReward(RewardComponent):
    """Negative delta MFE (raw, not per-nucleotide): a more negative MFE
    means a more stable structure, so delta_mfe < 0 → positive reward."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def compute(self, signals: StepSignals) -> float:
        return -signals.delta_mfe * self.scale

    def __repr__(self) -> str:
        return "mfe"


class CuriosityReward(RewardComponent):
    """RND intrinsic curiosity bonus.

    Not PopArt-normalised — RNDNetwork has its own running normaliser.
    The trainer adds it as a direct scalar bonus to the merged advantage.
    """

    def compute(self, signals: StepSignals) -> float:
        return signals.curiosity_reward

    def __repr__(self) -> str:
        return "curiosity"


# ---------------------------------------------------------------------------
# Reward composer — edit here to change the overall reward formula
# ---------------------------------------------------------------------------

class RewardComposer:
    """Computes raw per-component reward signals.

    Does NOT weight or combine them — that is done by ``PopArtMultiHead``
    in the trainer (main process), after per-component PopArt normalisation.

    Returns a plain ``{component_name: raw_value}`` dict so that
    ``RewardPipeline`` can forward the values to the info dict, and
    the trainer can normalise and weight them correctly.

    Usage
    -----
    composer = RewardComposer(components=[...], weights={"naturalness": 0.33, ...})
    raw = composer.compute(signals)   # {"naturalness": ..., "cai": ..., ...}
    """

    def __init__(
        self,
        components: List[RewardComponent],
        weights: Optional[Dict[str, float]] = None,
    ):
        self.components = components
        n = len(components)
        self.weights = weights or {repr(c): 1.0 / n for c in components}

    def compute(self, signals: StepSignals) -> Dict[str, float]:
        """Return raw per-component reward values keyed by component name."""
        return {repr(c): c.compute(signals) for c in self.components}


# ---------------------------------------------------------------------------
# Default composer (mirrors the original reward formula)
# ---------------------------------------------------------------------------

def build_default_composer(
    weights: Optional[Dict[str, float]] = None,
    use_rnd: bool = True,
) -> RewardComposer:
    """Build a composer with default components and importance weights."""
    components: List[RewardComponent] = [
        NaturalnessReward(),
        CAIReward(),
        MFEReward(),
    ]
    if use_rnd:
        components.append(CuriosityReward())

    default_weights = {
        "naturalness": 1,
        "cai": 1,
        "mfe": 1,
        "curiosity": 0.01,
    }
    return RewardComposer(components=components, weights=weights or default_weights)


# ---------------------------------------------------------------------------
# Reward pipeline — self-contained reward computation for the environment
# ---------------------------------------------------------------------------

class RewardPipeline:
    """Self-contained reward computation pipeline.

    Encapsulates all signal extraction (naturalness, MFE, CAI, RND curiosity),
    delta tracking, normalisation, and reward assembly.  The environment only
    needs to call ``reset()`` at episode start and ``step()`` each step,
    passing the raw CDS sequence and observation.

    To design a new reward, edit *this file only*:
      1. (Optional) Add fields to ``StepSignals`` for new raw signals.
      2. Compute the new signal in ``step()`` below.
      3. Add a ``RewardComponent`` subclass.
      4. Wire it into ``build_default_pipeline()`` / ``build_default_composer()``.
    """

    def __init__(
        self,
        composer: RewardComposer,
        score_model,
        tokenizer,
        prompt_len: int,
        device: str = "cuda",
        rnd_model=None,
        rnd_optimizer=None,
        min_codons: int = 5,
        mfe_interval: int = 1,
        nat_interval: int = 1,
        mfe_window_nt: int = 0,
        mfe_backend: str = "vienna",
        linearfold_binary: Optional[str] = None,
        linearfold_beam_size: int = 100,
        compile_score_model: bool = False,
    ):
        self.composer = composer
        self.score_model = copy.deepcopy(score_model)
        self.score_model.half().to(device)
        # Inference-only: eval mode + no autograd dropout/grad tracking.
        # compute_naturalness already runs under torch.no_grad().
        self.score_model.eval()
        # Compilation is opt-in: it can improve long runs, but changes startup
        # cost and backend requirements compared with the standard pipeline.
        if compile_score_model and hasattr(torch, "compile"):
            try:
                self.score_model = torch.compile(self.score_model, mode="reduce-overhead")
            except Exception:
                pass  # Fall back to uncompiled if compilation fails
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.device = device
        self.cai_calc = CodonAdaptationIndex(HUMAN_CODON_FREQ, CODON_SPACE)
        self.min_codons = min_codons  # extrinsic reward gated until this many codons
        self.rnd_model = rnd_model
        self.rnd_optimizer = rnd_optimizer
        if self.rnd_model is not None:
            self.rnd_model.to(self.device)
        self._prev_mfe = 0.0
        self._prev_cai = 0.0
        self._prev_nature = 0.0
        self._cai_log_sum = 0.0
        self._cai_len = 0
        self._cai_seen_codons = 0
        self._last_ss = ""  # cached secondary structure for skipped MFE steps
        # Interval subsampling: expensive signals (ViennaRNA MFE O(n^3), LM
        # naturalness forward) are only recomputed every N steps. On skipped
        # steps the previous value is reused so delta == 0 (no spurious reward
        # signal), and the true delta accumulates on the next computed step.
        # interval == 1 reproduces the original every-step behaviour.
        self.mfe_interval = max(1, int(mfe_interval))
        self.nat_interval = max(1, int(nat_interval))
        self.mfe_window_nt = max(0, int(mfe_window_nt))
        self.mfe_backend = str(mfe_backend or "vienna").lower()
        self.linearfold_binary = linearfold_binary
        self.linearfold_beam_size = int(linearfold_beam_size)
        self._step_count = 0
        # Pre-allocate reusable tensors for RND to avoid per-step allocation overhead
        self._rnd_obs_buffer: Optional[torch.Tensor] = None

    def reset(self, initial_cds: str = "", initial_tokens: Optional[List[int]] = None) -> None:
        """Reset per-episode delta-tracking state.

        If ``initial_cds`` / ``initial_tokens`` are provided, the prev-step
        baselines are seeded with the actual scores of the initial state so
        that the very first step does not produce a spurious delta spike.
        """
        if initial_cds and initial_tokens is not None:
            cai = self._reset_cai_state(initial_cds)
            self._prev_cai = cai if cai is not None else 0.0
            _, mfe = compute_mfe(
                initial_cds,
                window_nt=self.mfe_window_nt,
                backend=self.mfe_backend,
                linearfold_binary=self.linearfold_binary,
                linearfold_beam_size=self.linearfold_beam_size,
            )
            self._prev_mfe = mfe
            self._prev_nature = self._score_naturalness(initial_tokens)
        else:
            self._prev_mfe = 0.0
            self._prev_cai = 0.0
            self._prev_nature = 0.0
            self._reset_cai_state(initial_cds)
        self._step_count = 0

    def _reset_cai_state(self, cds_seq: str) -> Optional[float]:
        """Reset incremental CAI state and return the CAI for ``cds_seq``."""
        self._cai_log_sum = 0.0
        self._cai_len = 0
        self._cai_seen_codons = len(cds_seq) // 3
        for i in range(0, len(cds_seq) - 2, 3):
            codon = cds_seq[i:i + 3].upper()
            aa = CODON_SPACE.get(codon)
            if aa is None or aa == "*":
                continue
            w = self.cai_calc.w_table.get(codon, 0.0)
            if w <= 0.0:
                continue
            self._cai_log_sum += math.log(w)
            self._cai_len += 1
        if self._cai_len == 0:
            return None
        return round(math.exp(self._cai_log_sum / self._cai_len), 4)

    def _update_cai(self, cds_seq: str) -> Optional[float]:
        """Incrementally update CAI for append-only CDS sequences.

        The fast env appends one codon per step. In that common path CAI is
        O(1). If a caller provides a non-append-only sequence, fall back to a
        full state rebuild to preserve correctness.
        """
        n_codons = len(cds_seq) // 3
        if n_codons != self._cai_seen_codons + 1:
            return self._reset_cai_state(cds_seq)

        codon = cds_seq[-3:].upper()
        self._cai_seen_codons = n_codons
        aa = CODON_SPACE.get(codon)
        if aa is not None and aa != "*":
            w = self.cai_calc.w_table.get(codon, 0.0)
            if w > 0.0:
                self._cai_log_sum += math.log(w)
                self._cai_len += 1
        if self._cai_len == 0:
            return None
        return round(math.exp(self._cai_log_sum / self._cai_len), 4)

    def step(
        self,
        cds_seq: str,
        current_tokens: List[int],
        obs: np.ndarray,
        force_metrics: bool = False,
    ) -> Tuple[float, Dict]:
        """Compute reward and info dict from raw env state.

        Parameters
        ----------
        cds_seq : current CDS nucleotide sequence (no prefix).
        current_tokens : full token-id list (prompt + generated).
        obs : current observation array (for RND).

        Returns
        -------
        (reward, info_dict)
        """
        self._step_count += 1
        reward_t0 = time.perf_counter()
        t0 = time.perf_counter()
        # --- Naturalness (subsampled) ---
        if force_metrics or self.nat_interval == 1 or (self._step_count % self.nat_interval == 0):
            nature_score = self._score_naturalness(current_tokens)
        else:
            nature_score = self._prev_nature  # reuse last → delta == 0
        time_naturalness = time.perf_counter() - t0
        delta_nature = nature_score - self._prev_nature
        self._prev_nature = nature_score

        t0 = time.perf_counter()
        # --- MFE (raw delta, subsampled) ---
        if force_metrics or self.mfe_interval == 1 or (self._step_count % self.mfe_interval == 0):
            ss, mfe = compute_mfe(
                cds_seq,
                window_nt=self.mfe_window_nt,
                backend=self.mfe_backend,
                linearfold_binary=self.linearfold_binary,
                linearfold_beam_size=self.linearfold_beam_size,
            )
        else:
            # Reuse the last ss/mfe; delta_mfe == 0 this step.
            ss, mfe = self._last_ss, self._prev_mfe
        time_mfe = time.perf_counter() - t0
        delta_mfe = mfe - self._prev_mfe
        self._prev_mfe = mfe
        self._last_ss = ss

        t0 = time.perf_counter()
        # --- CAI ---
        cai = self._update_cai(cds_seq)
        time_cai = time.perf_counter() - t0
        cai_safe = cai if cai is not None else 0.0
        delta_cai = cai_safe - self._prev_cai
        self._prev_cai = cai_safe

        t0 = time.perf_counter()
        # --- RND curiosity ---
        if self.rnd_model is not None:
            # Reuse pre-allocated buffer to avoid per-step tensor allocation
            if self._rnd_obs_buffer is None or self._rnd_obs_buffer.shape[1] != obs.shape[0]:
                self._rnd_obs_buffer = torch.empty((1, obs.shape[0]), dtype=torch.float32, device=self.device)
            self._rnd_obs_buffer[0] = torch.from_numpy(obs)
            curiosity_raw_t = self.rnd_model.compute_rnd_intrinsic_reward(self._rnd_obs_buffer)
            self.rnd_optimizer.zero_grad()
            curiosity_raw_t.backward()
            self.rnd_optimizer.step()
            curiosity_reward = curiosity_raw_t.item()
        else:
            curiosity_reward = 0.0
        time_rnd = time.perf_counter() - t0

        # --- Minimum-length gate ---
        # Short sequences produce degenerate metric values (CAI=1 from ATG alone,
        # MFE≈0 because <18 nt can't form structure, high naturalness from few tokens).
        # Skip the extrinsic composer entirely; only curiosity reward is given.
        n_codons = len(cds_seq) // 3
        extrinsic_active = n_codons >= self.min_codons

        if extrinsic_active:
            signals = StepSignals(
                cds_seq=cds_seq,
                mfe=mfe, delta_mfe=delta_mfe,
                cai=cai, delta_cai=delta_cai,
                nature_score=nature_score, delta_nature=delta_nature,
                curiosity_reward=curiosity_reward,
            )
            raw = self.composer.compute(signals)
            # Pre-normalisation weighted sum — used only so the trainer can log
            # episode returns in the original reward scale.  PopArtMultiHead
            # normalises per-head returns during GAE computation.
            reward = sum(raw.get(k, 0.0) * w for k, w in self.composer.weights.items())
        else:
            # Min-codons gate: skip extrinsic signals, only give curiosity.
            # Zeros keep PopArt stats clean (no degenerate short-seq values).
            raw = {repr(c): 0.0 for c in self.composer.components}
            raw["curiosity"] = curiosity_reward
            reward = curiosity_reward * self.composer.weights.get("curiosity", 0.0)

        # --- Endpoint reporting metrics ---
        # During accelerated training, reward MFE may be computed sparsely, on a
        # suffix window, and/or with LinearFold.  Those values are appropriate
        # for reward deltas, but completed-episode quality metrics written to
        # CSV/W&B should remain comparable across accelerated and exact runs.
        # Therefore, at terminal states, report full-length ViennaRNA MFE/SS in
        # the public ``mfe``/``ss`` fields while leaving raw reward components
        # unchanged.
        report_ss, report_mfe = ss, mfe
        if force_metrics:
            try:
                report_ss, report_mfe = compute_mfe(cds_seq, window_nt=0, backend="vienna")
            except Exception:
                report_ss, report_mfe = ss, mfe

        # --- Info dict ---
        # raw_<name> fields are read by the trainer to extract per-head reward vectors.
        info: Dict = {
            "mfe": report_mfe,
            "cai": cai,
            "nature_score": nature_score,
            **{f"raw_{k}": v for k, v in raw.items()},
            "ss": report_ss,
            "cds": cds_seq,
            "extrinsic_active": extrinsic_active,
            "time_reward_total": time.perf_counter() - reward_t0,
            "time_reward_naturalness": time_naturalness,
            "time_reward_mfe": time_mfe,
            "time_reward_cai": time_cai,
            "time_reward_rnd": time_rnd,
            "mfe_backend": self.mfe_backend,
            "reward_mfe": mfe,
            "reported_mfe_backend": "vienna_full" if force_metrics else self.mfe_backend,
        }

        return reward, info

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _score_naturalness(self, current_tokens: List[int]) -> float:
        """Naturalness of the generated CDS conditioned on the prompt."""
        prompt_ids = current_tokens[:self.prompt_len]
        cds_ids = current_tokens[self.prompt_len:]
        return compute_naturalness(self.score_model, prompt_ids, cds_ids, self.device)


# ---------------------------------------------------------------------------
# Default pipeline factory
# ---------------------------------------------------------------------------

def build_default_pipeline(
    score_model,
    tokenizer,
    prompt_len: int,
    device: str = "cuda",
    weights: Optional[Dict[str, float]] = None,
    use_rnd: bool = True,
    rnd_model=None,
    rnd_optimizer=None,
    min_codons: int = 5,
    mfe_interval: int = 1,
    nat_interval: int = 1,
    mfe_window_nt: int = 0,
    mfe_backend: str = "vienna",
    linearfold_binary: Optional[str] = None,
    linearfold_beam_size: int = 100,
    compile_score_model: bool = False,
) -> RewardPipeline:
    """Build a complete reward pipeline with default components.

    This is the main entry point for training scripts.  PopArt normalisation
    is NOT included here — it lives in PopArtMultiHead in the trainer (main process).
    """
    composer = build_default_composer(weights=weights, use_rnd=use_rnd)
    return RewardPipeline(
        composer=composer,
        score_model=score_model,
        tokenizer=tokenizer,
        prompt_len=prompt_len,
        device=device,
        rnd_model=rnd_model,
        rnd_optimizer=rnd_optimizer,
        min_codons=min_codons,
        mfe_interval=mfe_interval,
        nat_interval=nat_interval,
        mfe_window_nt=mfe_window_nt,
        mfe_backend=mfe_backend,
        linearfold_binary=linearfold_binary,
        linearfold_beam_size=linearfold_beam_size,
        compile_score_model=compile_score_model,
    )
