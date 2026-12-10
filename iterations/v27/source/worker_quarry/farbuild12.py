fd=np.load(W/'mvs_far11'/'outer_surface11.npz')
# Replace speculative concentric placeholder mine and its distant sealed wall, not rectangular camera projections.
for oldterr in [terr,hills]:
 for colold in list(oldterr.users_collection):
  if colold==land:colold.objects.unlink(oldterr)
newco=add_obj('G27R12 | Metrically resected exterior mining landforms and cap-rock scarps',fd['p'].tolist(),fd['f'].tolist(),terrainpal,land,fd['mi']);newco.data.polygons.foreach_set('use_smooth',np.ones(len(newco.data.polygons),bool));newco['reference']='Native 2019 multi-view ground features in metric world XYZ. Up to 116k multi-view depth confirmations, local feature weights and uncertainty. Original sixty all-round concentric strips removed. No flat backdrops, no unlit image transfer; unsupported sides are extrapolated low-frequency terrain, not claimed measurement.'
