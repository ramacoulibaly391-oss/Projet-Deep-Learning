import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@keras.utils.register_keras_serializable(package="cacao")
class EspacesCouleur(layers.Layer):
    # Ajoute à l'image RGB (0..1) ses canaux HSV et CIELAB : 9 canaux en sortie (R G B H S V L* a* b*, échelles ramenées vers 0..1).
    def call(self, x):
        hsv = tf.image.rgb_to_hsv(x)
        lin = tf.where(x > 0.04045, tf.pow((x + 0.055) / 1.055, 2.4), x / 12.92)
        M = tf.constant([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
        xyz = tf.tensordot(lin, tf.transpose(M), axes=1) / tf.constant([0.95047, 1.0, 1.08883])
        f = tf.where(xyz > 0.008856, tf.pow(tf.maximum(xyz, 1e-6), 1.0 / 3.0), 7.787 * xyz + 16.0 / 116.0)
        L = 116.0 * f[..., 1] - 16.0; a = 500.0 * (f[..., 0] - f[..., 1]); b = 200.0 * (f[..., 1] - f[..., 2])
        return tf.concat([x, hsv, tf.stack([L / 100.0, a / 128.0, b / 128.0], axis=-1)], axis=-1)
    def compute_output_shape(self, s): return (*s[:-1], 9)

@keras.utils.register_keras_serializable(package="cacao")
class LuminositeAleatoire(layers.Layer):
    # Multiplie l'image par un facteur tiré entre 1-a et 1+a (seulement à l'entraînement).
    def __init__(self, amplitude=0.15, **kw): super().__init__(**kw); self.amplitude = amplitude
    def call(self, x, training=None):
        if not training: return x
        f = tf.random.uniform((tf.shape(x)[0], 1, 1, 1), 1 - self.amplitude, 1 + self.amplitude)
        return tf.clip_by_value(x * f, 0.0, 1.0)
    def get_config(self): return {**super().get_config(), "amplitude": self.amplitude}


@keras.utils.register_keras_serializable(package="cacao")
class PositionApprise(layers.Layer):
    # Ajoute un vecteur de position appris à chaque jeton (région de l'image).
    def build(self, s): self.pos = self.add_weight(shape=(1, s[1], s[2]), initializer="random_normal", name="pos")
    def call(self, x): return x + self.pos


@keras.utils.register_keras_serializable(package="cacao")
class ANFIS(layers.Layer):
    # Couche neuro-floue de type Takagi-Sugeno d'ordre 1.
    # Règle r : SI x1 est proche de c[r,1] ET ... ET xd est proche de c[r,d] (fonctions d'appartenance gaussiennes de largeurs s[r,i])
    # ALORS sortie_k = somme_i p[r,i,k] * x_i + b[r,k].
    # Sortie : somme des conséquents pondérée par les forces d'activation normalisées des règles.
    def __init__(self, regles=12, classes=3, **kw): super().__init__(**kw); self.regles, self.classes = regles, classes
    def build(self, s):
        d = s[-1]
        self.c = self.add_weight(shape=(self.regles, d), initializer=keras.initializers.RandomNormal(0, 1), name="centres")
        self.s = self.add_weight(shape=(self.regles, d), initializer=keras.initializers.Constant(0.5413), name="largeurs")   # softplus(0.5413) = 1
        self.p = self.add_weight(shape=(self.regles, d, self.classes), initializer="glorot_uniform", name="consequents")
        self.b = self.add_weight(shape=(self.regles, self.classes), initializer="zeros", name="biais")
    def activations(self, x):
        sigma = tf.nn.softplus(self.s) + 0.05
        z = (x[:, None, :] - self.c[None]) / sigma[None]
        return tf.nn.softmax(-0.5 * tf.reduce_sum(tf.square(z), axis=-1), axis=-1)       # forces d'activation normalisées (B, règles)
    def call(self, x):
        w = self.activations(x)
        y = tf.einsum("bd,rdk->brk", x, self.p) + self.b
        return tf.einsum("br,brk->bk", w, y)
    def get_config(self): return {**super().get_config(), "regles": self.regles, "classes": self.classes}


