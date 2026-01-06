import pandas as pd

df = pd.read_csv(
    "gene_expression.txt",
    sep="\t"
)

print(df.head())
print(df.shape)
