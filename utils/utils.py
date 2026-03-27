def prefix_amino_acid(seq):
    return [f"A_{aa}" for aa in seq]

def prefix_utr(seq):
    return [f"U_{base}" for base in seq]

def prefix_cds(seq):
    return [f"C_{seq[i:i+3]}" for i in range(0, len(seq), 3)]

# 反向函数：带前缀的氨基酸列表 -> 原始氨基酸序列
def remove_prefix_amino_acid(prefixed_seq):
    return "".join([x[2:] if x.startswith("A_") else x for x in prefixed_seq])

# 反向函数：带前缀的UTR序列 -> 原始UTR序列
def remove_prefix_utr(prefixed_seq):
    return "".join([x[2:] if x.startswith("U_") else x for x in prefixed_seq])

# 反向函数：带前缀的CDS序列 -> 原始CDS序列
def remove_prefix_cds(prefixed_seq):
    return "".join([x[2:] if x.startswith("C_") else x for x in prefixed_seq])
