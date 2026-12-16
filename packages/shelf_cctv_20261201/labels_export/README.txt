All28 c6c camera files have label records. 10 upright files are verified rotated copies, leaving18 unique source images.
Split:16 train,1 validation140440,1 heldout test164611. Product identities are high-confidence automatic/previously reviewed annotations, not fully new human gold.
Only clear foreground goods on the two main shelves are positives. Unknown, moved, occluded and unannotated rear goods must be ignored.
YOLO labels here refer to original-file orientation. November30 raw files are upside down; training used upright normalized images.
DO NOT directly train ordinary YOLO on these partially labeled raw photos as full negatives. Use the prepared masked training views in the dataset folder/run data.yaml.
Internal business names: green/red/yellow Pringles = Lays Cucumber/Barbecue/Original. The104-SKU ID map is unchanged.
