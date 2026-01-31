import os
import warnings



# == Setup the chromaDB ==
import chromadb
from chromadb.utils.embedding_functions import OpenCLIPEmbeddingFunction
from chromadb.utils.data_loaders import ImageLoader

# create a chromadb object
chroma_client = chromadb.PersistentClient(path="./data/flower.db")

# instantiate image loader
image_loader = ImageLoader()

# instantiate multimodal embedding function
embedding_function = OpenCLIPEmbeddingFunction()

# create the collection, - vector database
flower_collection = chroma_client.get_or_create_collection(
    "flowers_collection",
    embedding_function=embedding_function,
    data_loader=image_loader,
)

ids = []
uris = []
dataset_folder = "./dataset/flowers-102-categories"

### Iterate over each file in the dataset folder -- uncomment this for the first time run ###
for i, filename in enumerate(sorted(os.listdir(dataset_folder))):
    if filename.endswith(".png"):
        file_path = os.path.join(dataset_folder, filename)

        # Append id and uri to respective lists
        ids.append(str(i))
        uris.append(file_path)

# # Assuming multimodal_db is already defined and available
flower_collection.add(ids=ids, uris=uris)  # Uncomment to add images to the database

print("Images added to the database.")

# Validate the VectorDB with .count()
print(flower_collection.count())  # res: 500
