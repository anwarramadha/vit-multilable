Generate result

# The Process and Results
## Preprocessing
I preprocessed the images by resizing them to 224x224 pixels and addding padding where necessary to maintain aspect ratio. This ensures compatibility with the input requirements of both ViT and CNN models. All preprocessed images were saved in the `datasets/preprocessed` directory.

## Training
I trained both the ViT with 10 epochs and the CNN model for 30 epochs on the multi-label dataset. The training process included data augmentation techniques to improve model generalization. I set the data train/validation split to 90/10, because of the limited dataset size.

## Inference
After training, I performed inference on a set of random images to evaluate the models' performance in predicting multiple labels. Firstly, I preprocessed the image using the same preprocessing steps as during training. Then, I passed the image through both models to obtain predicted labels.

## ViT Multi-label Image Classification
Epoch 28/30
Train Loss: 0.0627 | Val Loss: 0.3054
Random Image Predictions: All labels predicted correctly

## CNN Multi-label Image Classification
Random Image Predictions: From 4 labels, 1 predicted correctly

## What's Next
Integrate the image classification models into a LLM model to provide more accurate box price estimation based on the detected lid types and other properties.