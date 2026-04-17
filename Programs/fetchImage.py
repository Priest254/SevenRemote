import requests
import os.path
import geopandas  as gpd

# Enter your Google Maps API Key
api_key = 'AIzaSyBqPvOpTKpgxfs3HqhzV4ScfhmD1Av0ejU'

#Read Shapefile
shp_dir = "C:/Users/Quspy_T/Documents/Seven Remote/Data/Data Shapefiles/Urban.shp"
shp_file = gpd.read_file(shp_dir)
coords = shp_file['geometry']

# loop through each Point
for coord in coords:
    #coordinates of the point
    lat = f"{coord.y}"
    lng = f"{coord.x}"

    # Getting the image
    if os.path.isfile(f'C:/users/Quspy_t/Documents/Seven Remote/Data/EarthImagery/Urban/U {lat} {lng}.jpg'):#If image already exists
        #Do nothing
        #print("Not me")
        pass
    else:
        #Changeable directories used
        with open(f'C:/users/Quspy_t/Documents/Seven Remote/Data/EarthImagery/Urban/U {lat} {lng}.jpg', 'wb') as f:
            # Construct the URL for the Google Maps Static API
            url = 'https://maps.googleapis.com/maps/api/staticmap?center='+lat+','+lng+'&scale=1&zoom=19&size=180x180&maptype=satellite&key='+api_key

            # Make the request to the Google Maps Static API
            response = requests.get(url)
            f.write(response.content)#writing file

            # print the coordinates
            print('latitude:', lat, 'longitude:', lng)
