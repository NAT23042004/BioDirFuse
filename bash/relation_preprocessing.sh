echo "Preprocessing UMLS relations..."
uv run scripts/preprocessing/umls/relation_preprocess_umls.py

echo "Preprocessing STITCH relations..."
uv run scripts/preprocessing/stitch/relation_preprocess_stitch.py

echo "Preprocessing DisGeNET relations..."
uv run scripts/preprocessing/disgenet/relation_preprocess_disgenet.py

echo "Finished preprocessing relations!"