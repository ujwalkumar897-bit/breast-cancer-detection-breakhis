from pathlib import Path
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
DATA=Path("data/processed/test"); ds=tf.keras.utils.image_dataset_from_directory(DATA,image_size=(224,224),batch_size=16,label_mode="binary",shuffle=False)
model=tf.keras.models.load_model("artifacts/best.keras"); y=tf.concat([labels for _,labels in ds],0).numpy().ravel().astype(int); pred=(model.predict(ds).ravel()>=.5).astype(int)
print(classification_report(y,pred,target_names=ds.class_names)); print(confusion_matrix(y,pred))
