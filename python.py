import requests
import os
import time
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.decomposition import PCA
from sklearn.svm import SVC
import joblib

key = {'x-api-key': 'live_gsF7RBy5YXSHLapf6Mw7XX2F93WVZXGPOejnJH2RaGNz4DzynSn4Tn3ZpqT7cbw3'}

'''
1-9 import libraries, added along the way
11 api key for scraping data on cat api

get breed function getting all the breed names and image id from the api  and puts in a dictionary where name is the key and id is the value
'''
def get_breeds():
    breeds = requests.get(
        'https://api.thecatapi.com/v1/breeds',
        headers=key
    ).json()
    return {breed['name']: breed['id'] for breed in breeds}


'''
22 function to get all photos, 
loops through the api using the dictionary to get the photos using the image id and automatically sorting into folders by breed name
'''
def get_all_photos():
    breeds = get_breeds()
    os.makedirs("cat_photos", exist_ok=True)
    for breed_name, breed_id in breeds.items():
        breed_folder = f"cat_photos/{breed_name}"
        os.makedirs(breed_folder, exist_ok=True)
        photos = requests.get(
            f"https://api.thecatapi.com/v1/images/search?breed_ids={breed_id}&limit=100",
            headers=key
        ).json()
        for n, photo in enumerate(photos, start=1):
            img = requests.get(photo["url"]).content
            with open(f"{breed_folder}/{breed_name}_{n}.jpg", "wb") as f:
                f.write(img)
            time.sleep(0.1) 

# get_all_photos()
'''
os makdir is similar to the terminal command, making a folder directory
i made a big folder called cat photos and individual breed folders within it

##enumerate so the photos are cat1, cat2,cat3

time.sleep to limit the flow so the scraping won't exceed the rate limit of the api- crash
45 run function- dont need anymore since already got all photos after running it once


'''

# AI TRAINING
input_dir = "/Users/tigertsang/Desktop/python project/cat_photos_kaggle"
categories = [name for name in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, name))]
data = []
labels = []
'''
categories- read breed names--> tells the ai the categories it will learn, 
'''

for category_idx, category in enumerate(categories):
    category_folder = os.path.join(input_dir, category)
    files = os.listdir(category_folder)

'''
for loops- turning the photos , resize, into arrays, numbers representing the pixels of the images, every photo is a list for the computer to read
'''
    for file in files:
        img_path = os.path.join(input_dir, category, file)
        img = Image.open(img_path).convert("RGB")          
        img = img.resize((128, 128))
        data.append(np.array(img).flatten() / 255.0)      

        labels.append(category)

data = np.array(data)
labels = np.array(labels)

# train test split
x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)
'''
xtrain, xtest, y... -->  portions the training data , one part to train the ai, and the rest is used to test it,
 for example 10 packets of quizes,  student uses eigth of them to learn and the other two to test their learning
in this case the quizes are the photos
'''
# train classifier
pca = PCA(n_components=300)
x_train = pca.fit_transform(x_train)
x_test = pca.transform(x_test)
'''
pca- transform the data into PCA  format, which squashes the image data from about 50,000numbers to 150 numbers, keeping the important parts
(cat photo example, cuts off the background stuff only focusing on the cat, and more specifically their features like fur, ears, eyes,...)
'''
classifier = SVC()

parameters = [{'gamma': [0.001, 0.0001], 'C': [10, 100, 1000], 'kernel': ['rbf']}]
grid_search = GridSearchCV(classifier, parameters, cv=3)

'''
classifier-  support vector classifier, one of the support vector machines- the main classifying part- the svc draws a line to separate the categories, so when you give a new cat photo it determines where that lands in, the
gamma and c value are the parameters of that line drewn; gamma is how flexible that line is, and the c value is the tolerance of how accurate the line is.
gridsearchcv uses the parameters and chooses the best combination out of the given gamma and c values since there are many vlaues for each

'''
print("Training started")
grid_search.fit(x_train, y_train)
print("Training finished")
print("Test accuracy:", grid_search.score(x_test, y_test) * 100, "%")
'''
trains and gives an accuracy score- gridsearch.fit
 
joblib saves the ai so can be used again without retraining everytime- dont rlly know how it works
'''
        

#save machine
joblib.dump(grid_search, "cat_classifier.pkl")
joblib.dump(pca, "cat_pca.pkl")


#run ai
def predict_breed_from_image(image_path):
    model = joblib.load("cat_classifier.pkl")
    pca = joblib.load("cat_pca.pkl")
    img = Image.open(image_path).convert("RGB")
    img = img.resize((128, 128))
    x = np.array(img).flatten() / 255.0
    x = pca.transform(x.reshape(1, -1))
    return model.predict(x)[0]
'''
predictbreedfromimage does the same, pixilizing  an image and making array and putting it into the machine
'''
print(predict_breed_from_image('/Users/tigertsang/Desktop/python project/test2.jpg'))



'''

#/255s are the colors, split into 255 color codes, dark 0 and 255 bright
# reshape(1,-1) forces into a one row table becasue the machine doesnt support flat lists
'''