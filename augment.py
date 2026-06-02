import cv2
import numpy as np
import os
from pathlib import Path


class AugmentadorDatos:
    def __init__(self, carpeta_entrada_img='data_labeled/images', 
                 carpeta_entrada_label='data_labeled/labels',
                 carpeta_salida_img='data_augmented/images',
                 carpeta_salida_label='data_augmented/labels',
                 aumentos_por_imagen=5):
        self.carpeta_entrada_img = carpeta_entrada_img
        self.carpeta_entrada_label = carpeta_entrada_label
        self.carpeta_salida_img = carpeta_salida_img
        self.carpeta_salida_label = carpeta_salida_label
        self.aumentos_por_imagen = aumentos_por_imagen
        self.contador = 0
    
    def cargar_imagenes(self):
        """Carga todas las imágenes etiquetadas"""
        extensiones = {'.jpg', '.jpeg', '.png', '.bmp'}
        imagenes = [f for f in os.listdir(self.carpeta_entrada_img) 
                   if os.path.splitext(f)[1].lower() in extensiones]
        return sorted(imagenes)
    
    def leer_etiquetas(self, nombre_archivo):
        """Lee las etiquetas YOLO de un archivo"""
        nombre_base = os.path.splitext(nombre_archivo)[0]
        archivo_label = os.path.join(self.carpeta_entrada_label, f"{nombre_base}.txt")
        
        etiquetas = []
        if os.path.exists(archivo_label):
            with open(archivo_label, 'r') as f:
                for linea in f.readlines():
                    if linea.strip():
                        etiquetas.append(linea.strip())
        
        return etiquetas
    
    def guardar_etiquetas(self, nombre_archivo, etiquetas):
        """Guarda las etiquetas en formato YOLO"""
        archivo_label = os.path.join(self.carpeta_salida_label, f"{nombre_archivo}.txt")
        with open(archivo_label, 'w') as f:
            f.write('\n'.join(etiquetas))
    
    def rotar_imagen(self, imagen, angulo):
        """Rota la imagen y ajusta las etiquetas"""
        h, w = imagen.shape[:2]
        centro = (w // 2, h // 2)
        matriz_rotacion = cv2.getRotationMatrix2D(centro, angulo, 1.0)
        imagen_rotada = cv2.warpAffine(imagen, matriz_rotacion, (w, h))
        return imagen_rotada
    
    def voltear_imagen(self, imagen, direccion):
        """Voltea la imagen (0=horizontal, 1=vertical)"""
        return cv2.flip(imagen, direccion)
    
    def ajustar_brillo(self, imagen, factor):
        """Ajusta el brillo de la imagen"""
        hsv = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 2] = hsv[:, :, 2] * factor
        hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    
    def agregar_ruido(self, imagen, intensidad=0.02):
        """Agrega ruido Gaussiano a la imagen"""
        ruido = np.random.normal(0, intensidad * 255, imagen.shape).astype(np.float32)
        imagen_ruidosa = cv2.add(imagen.astype(np.float32), ruido, dtype=cv2.CV_32F)
        return np.clip(imagen_ruidosa, 0, 255).astype(np.uint8)
    def desenfoque(self, imagen, kernel_size=5):
        """Aplica desenfoque Gaussiano"""
        return cv2.GaussianBlur(imagen, (kernel_size, kernel_size), 0)
    
    def recorte_aleatorio(self, imagen, min_area=0.7):
        """Recorta aleatoriamente la imagen"""
        h, w = imagen.shape[:2]
        
        factor = np.random.uniform(min_area, 1.0)
        nuevo_h = int(h * factor)
        nuevo_w = int(w * factor)
        
        y_inicio = np.random.randint(0, h - nuevo_h)
        x_inicio = np.random.randint(0, w - nuevo_w)
        
        imagen_recortada = imagen[y_inicio:y_inicio+nuevo_h, x_inicio:x_inicio+nuevo_w]
        imagen_resized = cv2.resize(imagen_recortada, (w, h))
        
        return imagen_resized
    
    def contrastar(self, imagen, factor):
        """Ajusta el contraste de la imagen"""
        lab = cv2.cvtColor(imagen, cv2.COLOR_BGR2LAB).astype(np.float32)
        l, a, b = cv2.split(lab)
        
        l = np.clip(l * factor, 0, 255)
        
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    
    def generar_aumentos(self, nombre_imagen, imagen, etiquetas):
        """Genera múltiples versiones aumentadas de la imagen"""
        aumentos = [
            ('original', imagen),
            ('rotado_15', self.rotar_imagen(imagen, 15)),
            ('rotado_-15', self.rotar_imagen(imagen, -15)),
            ('flip_h', self.voltear_imagen(imagen, 1)),
            ('brillo_+20', self.ajustar_brillo(imagen, 1.2)),
            ('brillo_-20', self.ajustar_brillo(imagen, 0.8)),
            ('ruido', self.agregar_ruido(imagen, 0.01)),
            ('desenfoque', self.desenfoque(imagen, 5)),
            ('contraste_+', self.contrastar(imagen, 1.2)),
            ('contraste_-', self.contrastar(imagen, 0.8)),
        ]
        
        nombre_base = os.path.splitext(nombre_imagen)[0]
        
        for idx, (tipo_aumento, imagen_aumentada) in enumerate(aumentos[:self.aumentos_por_imagen]):
            nombre_salida = f"{nombre_base}_aug_{idx}_{tipo_aumento}"
            
            archivo_salida = os.path.join(self.carpeta_salida_img, f"{nombre_salida}.jpg")
            cv2.imwrite(archivo_salida, imagen_aumentada)
            
            self.guardar_etiquetas(nombre_salida, etiquetas)
            
            self.contador += 1
            print(f"  ✓ {nombre_salida}.jpg")
    
    def ejecutar(self):
        """Ejecuta el aumentador de datos"""
        print("\n" + "=" * 60)
        print("GENERADOR DE DATOS AUMENTADOS")
        print("=" * 60)
        
        imagenes = self.cargar_imagenes()
        
        if not imagenes:
            print(f"No se encontraron imágenes en {self.carpeta_entrada_img}")
            return
        
        print(f"\nProcesando {len(imagenes)} imágenes...")
        print(f"Aumentos por imagen: {self.aumentos_por_imagen}\n")
        
        for idx, nombre_imagen in enumerate(imagenes):
            ruta_imagen = os.path.join(self.carpeta_entrada_img, nombre_imagen)
            imagen = cv2.imread(ruta_imagen)
            
            if imagen is None:
                print(f"⚠ Error al cargar: {nombre_imagen}")
                continue
            
            print(f"[{idx+1}/{len(imagenes)}] {nombre_imagen}")
            
            etiquetas = self.leer_etiquetas(nombre_imagen)
            self.generar_aumentos(nombre_imagen, imagen, etiquetas)
        
        print("\n" + "=" * 60)
        print(f"AUMENTACIÓN COMPLETADA")
        print(f"Total de imágenes generadas: {self.contador}")
        print("=" * 60)
        print("\nPróximo paso: python train.py")


if __name__ == '__main__':
    augmentador = AugmentadorDatos()
    augmentador.ejecutar()
