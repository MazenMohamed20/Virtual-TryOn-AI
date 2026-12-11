
from pathlib import Path

from src.tryon.image_utils import (
    load_image,
    prepare_image,
    save_image,
)

person_path = Path("data/human/person.webp")
garment_path = Path("data/garments/shirt.jpg")

for path in (person_path, garment_path):
    image = load_image(path)
    print(f"{path}: {image.size}, {image.mode}")

person = prepare_image(person_path, (768, 1024))

output = save_image(
    person,
    "data/outputs/person_prepared.jpg",
)

print(f"Prepared image saved to: {output}")
