# Flood Detection & Geospatial Feature Analysis Spec

## Objective
Train and develop an advanced computer vision and geospatial AI model capable of accurately detecting, identifying, and segmenting **roads, buildings, agricultural fields, and other important land features** from satellite imagery, aerial photographs, and geospatial maps. The primary objective is to use these detected features as a foundation for flood detection, flood extent mapping, and disaster impact assessment.

## 1. Land Feature Detection and Classification

### A. Road Detection
- Identify and segment visible roads, highways, streets, rural roads, bridges, and connecting pathways.
- Detect road boundaries, intersections, curves, and road networks.
- Distinguish paved/unpaved/dirt/gravel roads when resolution permits.
- Identify roads across agricultural, residential, urban, and rural areas.
- Extract road connectivity and represent detected road networks as geospatial vectors.
- Establish the pre-flood road network as a baseline for identifying roads affected or submerged by floodwater.

### B. Building Detection
- Detect and segment buildings, houses, commercial structures, industrial facilities, warehouses, and other man-made structures.
- Identify building footprints and estimate geographical boundaries.
- Distinguish buildings from roads, vegetation, open land, and other surface features.
- Detect building density and classify residential/commercial/industrial zones when possible.
- Generate building footprint masks and geospatial polygon data.
- Establish a baseline building inventory for assessing buildings potentially exposed to flooding.

### C. Agricultural Field and Land Detection
- Detect and segment agricultural fields, farmland, crop areas, grassland, and open fields.
- Identify field boundaries and distinguish individual agricultural plots.
- Differentiate agricultural land from forests, residential areas, roads, and water bodies.
- Identify variations in land cover and vegetation patterns.
- Generate field boundary masks and geospatial polygon representations.
- Establish baseline agricultural land coverage to identify fields affected by floodwater.

## 2. AI Model Training Requirements

- Use diverse, high-resolution satellite imagery, aerial photographs, and annotated geospatial datasets.
- Semantic segmentation: classify every pixel into its corresponding land-cover category.
- Instance segmentation: identify individual buildings and distinguish separate structures.
- Object detection: locate roads, buildings, and other geographical objects.
- Geospatial feature extraction: preserve original geographical coordinates and spatial relationships.
- Data augmentation: rotation, scaling, cropping, brightness/contrast changes, noise.
- Train/validate across different regions, seasons, weather conditions, and resolutions.
- Support urban and rural environments, including complex terrain and dense vegetation.

## 3. Flood Detection Integration

1. Analyze pre-flood imagery to establish baseline geographical features.
2. Analyze post-flood imagery to identify surface-condition changes.
3. Detect water bodies and distinguish floodwater from permanent rivers/lakes/ponds.
4. Identify roads partially or completely submerged.
5. Identify buildings located within or near detected flood zones.
6. Identify agricultural fields affected by floodwater.
7. Compare pre-flood and post-flood imagery to determine land-cover changes.
8. Generate flood extent maps showing affected geographical features.
9. Calculate estimated percentage of roads, buildings, and agricultural land affected by flooding.
10. Generate georeferenced flood impact layers for visualization and further analysis.

## 4. Expected Model Outputs

| Feature | Expected Output |
|---|---|
| Roads | Road segmentation masks and road network vectors |
| Buildings | Individual building detection and footprint polygons |
| Agricultural Fields | Field segmentation masks and boundary polygons |
| Water Bodies | Permanent water and floodwater segmentation |
| Flood-Affected Roads | Road segments intersecting detected flood areas |
| Flood-Affected Buildings | Buildings intersecting or exposed to flood zones |
| Flood-Affected Fields | Agricultural land affected by floodwater |
| Land Classification | Classified land-cover map |

## 5. Visualization Requirements

- Original satellite image display.
- AI-generated segmentation overlay.
- Individual feature layer visibility controls.
- Zooming and panning.
- Before-and-after imagery comparison.
- Flood extent visualization.
- Export detected features as GeoJSON, GeoTIFF, or other suitable geospatial formats.

Suggested color mapping:
- **Red:** Roads
- **Blue:** Buildings
- **Green:** Agricultural fields
- **Cyan:** Permanent water bodies
- **Yellow:** Detected floodwater
- **Orange:** Flood-affected buildings and infrastructure

## 6. Accuracy and Validation

Evaluate using:
- Intersection over Union (IoU)
- Mean Intersection over Union (mIoU)
- Precision and recall
- F1-score
- Detection accuracy
- Flood extent classification accuracy

Validate against manually annotated satellite imagery and independent geographical datasets.
Ensure the model does not incorrectly classify shadows, dark rooftops, roads, vegetation, or permanent water bodies as floodwater.

## 7. Current Repo Mapping (D_A_GeoFormer)

Current implemented classes in this repo's training/inference pipeline:
- `background`
- `building`
- `road`
- `flooded`

This covers the core flood-impact targets (roads/buildings/flooded areas) and provides the baseline for extending to agricultural-field and permanent-water separation. The dashboard reference selector supports pre/post or reference/current image comparison using the current checkpoint.
