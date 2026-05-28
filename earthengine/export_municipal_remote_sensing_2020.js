// Municipal remote-sensing features for poverty modeling, Mexico 2020.
//
// How to use:
// 1. Upload the 2020 municipal geometries to Earth Engine as a table asset.
//    The asset must include a string property named `cvegeo`.
// 2. Replace MUNICIPAL_ASSET below.
// 3. Run this script in the Earth Engine Code Editor.
// 4. Export the CSV to Drive and place it at:
//    data/features/municipal_remote_sensing_2020.csv

var MUNICIPAL_ASSET = 'users/YOUR_USER/mexico_municipios_2020';
var municipios = ee.FeatureCollection(MUNICIPAL_ASSET).map(function(f) {
  var cvegeo = ee.Algorithms.If(f.get('cvegeo'), f.get('cvegeo'), f.get('CVEGEO'));
  return f.set('cvegeo', ee.String(cvegeo));
});

var YEAR = 2020;
var START = ee.Date.fromYMD(YEAR, 1, 1);
var END = ee.Date.fromYMD(YEAR + 1, 1, 1);
var SCALE = 30;  // 30m keeps exports manageable; Sentinel-2 native 10m is heavier.
var TILE_SCALE = 4;

function maskS2sr(image) {
  // SCL classes: 3 shadow, 8/9 clouds, 10 cirrus, 11 snow.
  var scl = image.select('SCL');
  var valid = scl.neq(3)
    .and(scl.neq(8))
    .and(scl.neq(9))
    .and(scl.neq(10))
    .and(scl.neq(11));

  var scaled = image
    .select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12'])
    .multiply(0.0001)
    .rename(['blue', 'green', 'red', 'nir', 'swir1', 'swir2']);

  var ndvi = scaled.normalizedDifference(['nir', 'red']).rename('ndvi');
  var ndwi = scaled.normalizedDifference(['green', 'nir']).rename('ndwi');
  var ndbi = scaled.normalizedDifference(['swir1', 'nir']).rename('ndbi');
  var nbr = scaled.normalizedDifference(['nir', 'swir2']).rename('nbr');

  return scaled
    .addBands([ndvi, ndwi, ndbi, nbr])
    .updateMask(valid)
    .copyProperties(image, ['system:time_start']);
}

function seasonalComposite(months, prefix) {
  var filtered = s2.filter(ee.Filter.inList('month', months));
  var median = filtered.median();
  return median.rename(median.bandNames().map(function(name) {
    return ee.String(prefix).cat('_').cat(ee.String(name)).cat('_median');
  }));
}

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterDate(START, END)
  .filterBounds(municipios)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 60))
  .map(function(img) {
    return img.set('month', ee.Date(img.get('system:time_start')).get('month'));
  })
  .map(maskS2sr);

var annualMedian = s2.median();
var annualP10 = s2.reduce(ee.Reducer.percentile([10]));
var annualP90 = s2.reduce(ee.Reducer.percentile([90]));

annualMedian = annualMedian.rename(annualMedian.bandNames().map(function(name) {
  return ee.String('s2_annual_').cat(ee.String(name)).cat('_median');
}));
annualP10 = annualP10.rename(annualP10.bandNames().map(function(name) {
  return ee.String('s2_annual_').cat(ee.String(name));
}));
annualP90 = annualP90.rename(annualP90.bandNames().map(function(name) {
  return ee.String('s2_annual_').cat(ee.String(name));
}));

var dry = seasonalComposite([1, 2, 3, 4, 11, 12], 's2_dry');
var rainy = seasonalComposite([5, 6, 7, 8, 9, 10], 's2_rainy');

// Dynamic World starts in 2015 and provides per-pixel land-cover probabilities
// derived from Sentinel-2 at 10m. These class shares are cheap, strong features.
var dynamicWorld = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
  .filterDate(START, END)
  .filterBounds(municipios);

var dwMode = dynamicWorld.select('label').mode();
var dwClasses = [
  'water',
  'trees',
  'grass',
  'flooded_vegetation',
  'crops',
  'shrub_and_scrub',
  'built',
  'bare',
  'snow_and_ice'
];

var dwBands = ee.Image.cat(dwClasses.map(function(className, classId) {
  return dwMode.eq(classId).rename('dw_' + className + '_share');
}));

// VIIRS monthly night lights: annual mean radiance in 2020.
var viirs = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filterDate(START, END)
  .select('avg_rad')
  .mean()
  .rename('viirs_avg_rad_mean');

var featureImage = annualMedian
  .addBands(annualP10)
  .addBands(annualP90)
  .addBands(dry)
  .addBands(rainy)
  .addBands(dwBands)
  .addBands(viirs);

var meanReducer = ee.Reducer.mean();
var stdReducer = ee.Reducer.stdDev();
var pReducer = ee.Reducer.percentile([10, 50, 90]);
var reducer = meanReducer.combine(stdReducer, '', true).combine(pReducer, '', true);

var reduced = featureImage.reduceRegions({
  collection: municipios,
  reducer: reducer,
  scale: SCALE,
  tileScale: TILE_SCALE
});

// Keep cvegeo and exported features. Drop geometry to make the CSV lighter.
var output = reduced.map(function(f) {
  return ee.Feature(null, f.toDictionary());
});

Export.table.toDrive({
  collection: output,
  description: 'municipal_remote_sensing_2020',
  folder: 'earthengine_exports',
  fileNamePrefix: 'municipal_remote_sensing_2020',
  fileFormat: 'CSV'
});
