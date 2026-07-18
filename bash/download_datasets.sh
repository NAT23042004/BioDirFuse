if [ ! -d "data" ]; then
    echo "Creating data directory..."
    mkdir data
fi

echo "Downloading datasets..."
uv run download_datasets.py

echo "Standardizing datasets directory structure to follow the dataset schema."
mv data/Disease-Gene/facts data/Disease-Gene/background_knowledge
mv data/Protein-Chemical/facts data/Protein-Chemical/background_knowledge
mkdir data/umls/background_knowledge
mv data/umls/facts.txt data/umls/background_knowledge/facts.txt

echo "Done!"