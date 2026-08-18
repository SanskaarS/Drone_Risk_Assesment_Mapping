# =========================================================
# OWL-ViT CACHE SETUP (RUN ONCE ONLY)
# =========================================================

print("Starting OWL-ViT download + cache setup...")

from transformers import OwlViTProcessor, OwlViTForObjectDetection

# This downloads processor + config files
processor = OwlViTProcessor.from_pretrained(
    "google/owlvit-base-patch32"
)

print("Processor cached ✔")

# This downloads model weights
model = OwlViTForObjectDetection.from_pretrained(
    "google/owlvit-base-patch32"
)

print("Model cached ✔")

print("\nDONE ✔ OWL-ViT is now stored locally")
print("You can now use it offline in your drone project")