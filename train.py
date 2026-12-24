from pathlib import Path
import tensorflow as tf
DATA=Path("data/processed"); SIZE=(224,224); BATCH=16
train=tf.keras.utils.image_dataset_from_directory(DATA/"train",image_size=SIZE,batch_size=BATCH,label_mode="binary")
val=tf.keras.utils.image_dataset_from_directory(DATA/"val",image_size=SIZE,batch_size=BATCH,label_mode="binary")
base=tf.keras.applications.MobileNetV2(include_top=False,weights="imagenet",input_shape=(*SIZE,3)); base.trainable=False
inputs=tf.keras.Input((*SIZE,3)); x=tf.keras.applications.mobilenet_v2.preprocess_input(inputs); x=base(x,training=False); x=tf.keras.layers.GlobalAveragePooling2D()(x); x=tf.keras.layers.Dropout(.3)(x); out=tf.keras.layers.Dense(1,activation="sigmoid")(x)
model=tf.keras.Model(inputs,out); model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),loss="binary_crossentropy",metrics=["accuracy",tf.keras.metrics.AUC(name="auc")])
Path("artifacts").mkdir(exist_ok=True); model.fit(train,validation_data=val,epochs=10,callbacks=[tf.keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True),tf.keras.callbacks.ModelCheckpoint("artifacts/best.keras",save_best_only=True)])
