import kagglehub

# Download latest version
path = kagglehub.dataset_download("rounakbanik/the-movies-dataset")

print("Path to dataset files:", path)


# Data Collected from these : https://datasets.imdbws.com/ : """
# title.basics.tsv.gz, title ratings.tsv.gz, title.akas.tsv.gz but not used
# https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset/data - only the movies_metadata.csv used for genre based recommendation.