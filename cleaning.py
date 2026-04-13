from pathlib import Path

# Allowed RNA characters
VALID = set("ACGUN")

def clean_seq(seq: str) -> str:
    seq = seq.upper()
    seq = seq.replace("-", "")   # remove alignment gaps
    seq = seq.replace("T", "U")  # convert DNA to RNA
    # keep only valid characters
    return "".join([c for c in seq if c in VALID])


# 🔧 CHANGE THIS if needed
input_path = "ribozymes_expanded_raw.fasta"
output_path = "ribozymes_clean.fasta"

input_path = Path(input_path)
output_path = Path(output_path)

kept = 0
total = 0

with open(input_path, "r") as f, open(output_path, "w") as out:
    header = None
    seq = ""

    for line in f:
        line = line.strip()
        if not line:
            continue

        if line.startswith(">"):
            if seq:
                total += 1
                cleaned = clean_seq(seq)
                if len(cleaned) > 20:   # filter very short junk
                    out.write(header + "\n")
                    out.write(cleaned + "\n")
                    kept += 1
            header = line
            seq = ""
        else:
            seq += line

    # last sequence
    if seq:
        total += 1
        cleaned = clean_seq(seq)
        if len(cleaned) > 20:
            out.write(header + "\n")
            out.write(cleaned + "\n")
            kept += 1

print("=== CLEANING COMPLETE ===")
print(f"Total sequences: {total}")
print(f"Kept sequences: {kept}")
print(f"Output file: {output_path}")