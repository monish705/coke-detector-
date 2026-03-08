import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

# --- 1. DEFINE PATHS ---
# All paths are relative to this script

# Path to the model folder
MODEL_PATH = "my-finetuned-model" 

# Paths to your reference images
COKE_EXAMPLE_PATH = "coke_6.jpg"
NOT_COKE_EXAMPLE_PATH = "24_x_330ml_cans_with_202_lids-1000x1000.jpg"

# Path to your new test image
QUERY_IMAGE_PATH = "crowded_test.jpg"

# --- 2. LOAD MODEL & SETUP ---
try:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print(f"Loading model from '{MODEL_PATH}'...")
    model = SentenceTransformer(MODEL_PATH, device=device)

    # Load all images
    print("Loading reference images...")
    coke_example_img = Image.open(COKE_EXAMPLE_PATH)
    not_coke_example_img = Image.open(NOT_COKE_EXAMPLE_PATH)
    
    print(f"Loading query image: {QUERY_IMAGE_PATH}")
    query_img = Image.open(QUERY_IMAGE_PATH)

except FileNotFoundError as e:
    print(f"\n--- ERROR ---")
    print(f"Could not find file: {e.filename}")
    print("Please make sure your folder contains the model and all 3 images.")
    exit()
except Exception as e:
    print(f"An error occurred: {e}")
    exit()

# --- 3. GET EMBEDDINGS ---
print("Calculating image similarities...")
with torch.no_grad():
    coke_emb = model.encode(coke_example_img, convert_to_tensor=True, device=device)
    not_coke_emb = model.encode(not_coke_example_img, convert_to_tensor=True, device=device)
    query_emb = model.encode(query_img, convert_to_tensor=True, device=device)

# --- 4. CALCULATE & SHOW SIMILARITY ---
sim_to_coke = cos_sim(query_emb, coke_emb).item()
sim_to_not_coke = cos_sim(query_emb, not_coke_emb).item()

print(f"\nSimilarity to COKE: {sim_to_coke:.4f}")
print(f"Similarity to NOT COKE: {sim_to_not_coke:.4f}")
print("\n---")

# --- 5. FINAL RESULT ---
if sim_to_coke > sim_to_not_coke:
    print("✅ Result: This looks like COKE.")
else:
    print("❌ Result: This looks like NOT COKE.")