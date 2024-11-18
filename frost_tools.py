# check against MET's historical database Frost
import requests
# Frost api client ID
client_id = "ede9e306-2981-43ed-a3a9-b9e897e6d1d9"
# Define endpoint and parameters
endpoint = 'https://frost.met.no/observations/v0.jsonld'
parameters = {
    # get from adventdalen source
    'sources': 'T_SVVDATA',
    # T, precipitation amount, wind speed and direction
    'elements': 'wind_speed, wind_from_direction',
    'referencetime': '2024-08-26/2024-08-26',
}
# Issue an HTTP GET request
r = requests.get(endpoint, parameters, auth=(client_id,''))
# Extract JSON data
json = r.json()

# Check if the request worked, print out any errors
if r.status_code == 200:
    data = json['data']
    print('Data retrieved from frost.met.no!')
else:
    print('Error! Returned status code %s' % r.status_code)
    print('Message: %s' % json['error']['message'])
    print('Reason: %s' % json['error']['reason'])

breakpoint()

