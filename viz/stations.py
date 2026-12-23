"""Pull Dublin rail and tram stops out of the OpenStreetMap extract into assets/data/stations.json. Needs `osmium`."""
import json

import osmium

from viz.style import ROOT

if __name__ == "__main__":
    out = {"rail": {}, "tram": {}}
    pbf = str(ROOT / "geo_cache/ireland-latest.osm.pbf")
    for o in osmium.FileProcessor(pbf, osmium.osm.NODE).with_filter(osmium.filter.KeyFilter("railway")):
        t = o.tags; k = {"station": "rail", "stop": "rail", "tram_stop": "tram"}.get(t["railway"])
        if k and "name" in t and 53.1 < o.lat < 53.65 and -6.65 < o.lon < -5.95:
            out[k].setdefault(t["name"], []).append([round(o.lat, 5), round(o.lon, 5)])
    (ROOT / "assets/data").mkdir(exist_ok=True)
    (ROOT / "assets/data/stations.json").write_text(json.dumps({k: {n: [sum(c) / len(p) for c in zip(*p)] for n, p in v.items()} for k, v in out.items()}, ensure_ascii=False, indent=0))
