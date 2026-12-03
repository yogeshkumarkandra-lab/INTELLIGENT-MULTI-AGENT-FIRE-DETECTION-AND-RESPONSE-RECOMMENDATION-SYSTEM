import os
import shutil
import csv

# --------------------------------
# Paths
# --------------------------------

CONFIRE_FOLDER = "dataset/CONFIRE"
IMAGE_FOLDER = "dataset/CONFIRE/dataset_v2"
OUTPUT_FOLDER = "dataset/Classes/No_Fire"

# --------------------------------
# Create No_Fire folder
# --------------------------------

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# --------------------------------
# CSV file
# --------------------------------

csv_file = os.path.join(
    CONFIRE_FOLDER,
    "labels_v2.csv"
)

if not os.path.exists(csv_file):

    print("ERROR: labels_v2.csv not found")

    exit()

print("CSV found:")
print(csv_file)

# --------------------------------
# Find all images
# --------------------------------

image_files = {}

for root, dirs, files in os.walk(IMAGE_FOLDER):

    for file in files:

        if file.lower().endswith(
            (".jpg", ".jpeg", ".png", ".webp")
        ):

            image_files[file] = os.path.join(
                root,
                file
            )

print("Images found:", len(image_files))

# --------------------------------
# Read CSV
# --------------------------------

count = 0

with open(
    csv_file,
    "r",
    encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    print("CSV columns:", reader.fieldnames)

    for row in reader:

        label = row["label"].strip().lower()

        if label != "no fire":
            continue

        image_path = row["image_path"]

        image_name = os.path.basename(
            image_path
        )

        if image_name not in image_files:

            print(
                "Image not found:",
                image_name
            )

            continue

        source = image_files[image_name]

        extension = os.path.splitext(
            source
        )[1]

        new_filename = (
            "confire_"
            + str(count)
            + extension
        )

        destination = os.path.join(
            OUTPUT_FOLDER,
            new_filename
        )

        shutil.copy2(
            source,
            destination
        )

        count += 1

# --------------------------------
# Result
# --------------------------------

print()
print("================================")
print("CONFIRE MERGE COMPLETE")
print("================================")
print(
    "No Fire images copied:",
    count
)
print(
    "Saved to:",
    OUTPUT_FOLDER
)
print("================================")