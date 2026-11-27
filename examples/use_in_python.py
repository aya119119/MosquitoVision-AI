from mosquitovision import MosquitoClassifier

clf = MosquitoClassifier()                      # loads the model once
result = clf.predict("my_mosquito.jpg")         # path, bytes, PIL image or numpy array
print(result["label"], f"{result['confidence']:.1%}", "| certain:", result["certain"])
print(result["probabilities"])

# many images at once / a whole folder
# results = clf.predict_folder("photos/")
