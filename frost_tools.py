# check against MET's historical database Frost
import requests
# Frost api client ID
client_id = "ede9e306-2981-43ed-a3a9-b9e897e6d1d9"
# Define endpoint and parameters
endpoint = 'https://frost.met.no/observations/v0.jsonld'
parameters = {
    # get from adventdalen source
    'sources': '',
    # T, precipitation amount, wind speed and direction
    'elements': 'mean(air_temperature P1D),sum(precipitation_amount P1D),mean(wind_speed P1D), mean(wind_direction P1D)',
    'referencetime': '2024-08-26/2024-09-01',
}
# Issue an HTTP GET request
r = requests.get(endpoint, parameters, auth=(client_id,''))
# Extract JSON data
json = r.json()

