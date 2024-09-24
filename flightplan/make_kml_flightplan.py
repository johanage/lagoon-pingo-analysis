import simplekml

list2 = [
  ("NW boundary point", 78.23970, 15.74180),
  ("NE boundary point", 78.24195, 15.75078),
  ("SE boundary point", 78.23952, 15.76807),
  ("SW boundary point", 78.23754, 15.76032),
]

kml = simplekml.Kml()
for desc,lat,lon in list2:
    kml.newpoint(description=desc,
        coords=[(lon, lat)])  # lon, lat, optional height
# save KML to a file
kml.save("box_flight_lagoon_pingo.kml")
