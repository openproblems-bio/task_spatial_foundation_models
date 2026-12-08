# Computes the GloScope divergences between the samples, for script.py.
# Usage: Rscript gloscope.R <embedding.csv> <samples.txt> <dens> <dist_metric> <k> <seed> <output.csv>

args <- commandArgs(trailingOnly = TRUE)
embedding <- as.matrix(read.csv(args[[1]], header = FALSE))
samples <- readLines(args[[2]])
seed <- as.integer(args[[6]])

set.seed(seed)
divergences <- GloScope::gloscope(
  embedding,
  samples,
  dens = args[[3]],
  dist_metric = args[[4]],
  k = as.integer(args[[5]]),
  BPPARAM = BiocParallel::SerialParam(RNGseed = seed)
)

write.csv(as.matrix(divergences), args[[7]])
