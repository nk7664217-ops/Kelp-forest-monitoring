
import geopandas as gpd
import numpy as np
import urllib.request
from PIL import Image
from pathlib import Path
from rasterio.features import rasterize
from rasterio.transform import from_bounds

DATA = Path("data")
IMAGE_DIR = DATA / "images"
MASK_DIR = DATA / "masks"

IMAGE_DIR.mkdir(exist_ok=True)
MASK_DIR.mkdir(exist_ok=True)

gdf = gpd.read_file(DATA / "TRB_FloatingForests.gpkg")

# Convert polygon coordinates to longitude/latitude
if gdf.crs is not None:
    gdf = gdf.to_crs("EPSG:4326")

groups = gdf.groupby("zooniverse_id", sort=False)
saved = 0

for image_id, group in groups:
    if saved >= 100:
        break

    urls = group["image_url"].dropna()
    if urls.empty:
        continue

    image_path = IMAGE_DIR / f"{image_id}.jpg"
    mask_path = MASK_DIR / f"{image_id}.png"

    try:
        if not image_path.exists():
            urllib.request.urlretrieve(urls.iloc[0], image_path)

        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        # Use the satellite tile's geographic corners
        left = group["tile_lower_left_x_ll"].iloc[0]
        bottom = group["tile_lower_left_y_ll"].iloc[0]
        right = group["tile_upper_right_x_ll"].iloc[0]
        top = group["tile_upper_right_y_ll"].iloc[0]

        transform = from_bounds(
            left, bottom, right, top, width, height
        )

        shapes = [
            (geom, 1)
            for geom in group.geometry
            if geom is not None and not geom.is_empty
        ]

        mask = rasterize(
            shapes,
            out_shape=(height, width),
            transform=transform,
            fill=0,
            dtype="uint8"
        )

        Image.fromarray(mask * 255).save(mask_path)
        saved += 1
        print(f"Prepared {saved}/100")

    except Exception as error:
        print(f"Skipped {image_id}: {error}")

print(f"Finished! Prepared {saved} images.")
