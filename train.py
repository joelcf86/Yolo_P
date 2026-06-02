import os
import shutil
import random
from pathlib import Path

import cv2


def buscar_imagen_para_label(imagenes_root, nombre_base):
    extensiones = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    for ext in extensiones:
        ruta = Path(imagenes_root) / f"{nombre_base}{ext}"
        if ruta.exists():
            return ruta
    return None


def corregir_etiqueta_anticuada(linea, ancho, alto, display_width=800, display_height=600):
    partes = linea.strip().split()
    if len(partes) != 5:
        return None

    clase = partes[0]
    coords = [float(x) for x in partes[1:]]
    if all(0.0 <= v <= 1.0 for v in coords):
        return linea.strip()

    x_center, y_center, w, h = coords
    x_center = max(0.0, min(1.0, x_center * ancho / display_width))
    w = max(0.0, min(1.0, w * ancho / display_width))
    y_center = max(0.0, min(1.0, y_center * alto / display_height))
    h = max(0.0, min(1.0, h * alto / display_height))

    return f"{clase} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"


def corregir_labels_antiguas(dataset_root='dataset', display_width=800, display_height=600):
    corregidas = 0
    for subset in ['train', 'val', 'test']:
        labels_dir = Path(dataset_root) / 'labels' / subset
        images_dir = Path(dataset_root) / 'images' / subset

        if not labels_dir.exists() or not images_dir.exists():
            continue

        for label_path in labels_dir.glob('*.txt'):
            nombre_base = label_path.stem
            imagen_path = buscar_imagen_para_label(images_dir, nombre_base)
            if imagen_path is None:
                continue

            img = cv2.imread(str(imagen_path))
            if img is None:
                continue

            alto, ancho = img.shape[:2]
            with open(label_path, 'r', encoding='utf-8') as f:
                lineas = f.readlines()

            nuevas_lineas = []
            cambiado = False
            for linea in lineas:
                if not linea.strip():
                    continue
                nueva = corregir_etiqueta_anticuada(linea, ancho, alto, display_width, display_height)
                if nueva is None:
                    nueva = linea.strip()
                if nueva != linea.strip():
                    cambiado = True
                nuevas_lineas.append(nueva)

            if cambiado:
                with open(label_path, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(nuevas_lineas) + '\n')
                corregidas += 1

    if corregidas:
        print(f"Se corrigieron {corregidas} etiquetas antiguas en {dataset_root}/labels")
    return corregidas


class PrepararDataset:
    def __init__(self, carpeta_datos='data_augmented', carpeta_salida='dataset',
                 ratio_train=0.7, ratio_val=0.15, ratio_test=0.15):
        self.carpeta_datos = carpeta_datos
        self.carpeta_salida = carpeta_salida
        self.ratio_train = ratio_train
        self.ratio_val = ratio_val
        self.ratio_test = ratio_test
    
    def obtener_imagenes(self):
        """Obtiene todas las imágenes del dataset aumentado"""
        carpeta_img = os.path.join(self.carpeta_datos, 'images')
        extensiones = {'.jpg', '.jpeg', '.png', '.bmp'}
        imagenes = [f for f in os.listdir(carpeta_img) 
                   if os.path.splitext(f)[1].lower() in extensiones]
        return sorted(imagenes)
    
    def dividir_dataset(self, imagenes):
        """Divide el dataset en train, val y test"""
        random.shuffle(imagenes)
        
        n_total = len(imagenes)
        n_train = int(n_total * self.ratio_train)
        n_val = int(n_total * self.ratio_val)
        
        train = imagenes[:n_train]
        val = imagenes[n_train:n_train+n_val]
        test = imagenes[n_train+n_val:]
        
        return train, val, test
    
    def copiar_archivos(self, imagenes, conjunto):
        """Copia imágenes y etiquetas al directorio destino"""
        for nombre_imagen in imagenes:
            nombre_base = os.path.splitext(nombre_imagen)[0]
            
            ruta_img_src = os.path.join(self.carpeta_datos, 'images', nombre_imagen)
            ruta_label_src = os.path.join(self.carpeta_datos, 'labels', f"{nombre_base}.txt")
            
            ruta_img_dst = os.path.join(self.carpeta_salida, 'images', conjunto, nombre_imagen)
            ruta_label_dst = os.path.join(self.carpeta_salida, 'labels', conjunto, f"{nombre_base}.txt")
            
            shutil.copy2(ruta_img_src, ruta_img_dst)
            
            if os.path.exists(ruta_label_src):
                shutil.copy2(ruta_label_src, ruta_label_dst)
    
    def ejecutar(self):
        """Ejecuta la preparación del dataset"""
        print("\n" + "=" * 60)
        print("PREPARADOR DE DATASET PARA YOLO")
        print("=" * 60)
        
        imagenes = self.obtener_imagenes()
        
        if not imagenes:
            print(f"No se encontraron imágenes en {self.carpeta_datos}")
            return False
        
        print(f"\nTotal de imágenes: {len(imagenes)}")
        
        train, val, test = self.dividir_dataset(imagenes)
        
        print(f"  Train: {len(train)} ({len(train)/len(imagenes)*100:.1f}%)")
        print(f"  Val:   {len(val)} ({len(val)/len(imagenes)*100:.1f}%)")
        print(f"  Test:  {len(test)} ({len(test)/len(imagenes)*100:.1f}%)")
        
        print("\nCopiando archivos...")
        
        self.copiar_archivos(train, 'train')
        print(f"  ✓ Train completado")
        
        self.copiar_archivos(val, 'val')
        print(f"  ✓ Val completado")
        
        self.copiar_archivos(test, 'test')
        print(f"  ✓ Test completado")
        
        print("\n" + "=" * 60)
        print("DATASET PREPARADO")
        print("=" * 60)
        
        return True


def entrenar_yolo():
    """Entrena el modelo YOLO"""
    print("\n" + "=" * 60)
    print("ENTRENAMIENTO YOLO")
    print("=" * 60)
    
    try:
        from ultralytics import YOLO
    except ImportError:
        print("\n⚠ YOLOv8 no está instalado")
        print("Instala con: pip install ultralytics")
        return
    
    config_file = 'dataset.yaml'
    
    if not os.path.exists(config_file):
        print(f"⚠ Archivo {config_file} no encontrado")
        return
    
    print("\nCargando modelo YOLOv8n (nanomodel)...")
    model = YOLO('yolov8n.pt')
    
    print("Iniciando entrenamiento...")
    print("Parámetros:")
    print("  - Epochs: 25")
    print("  - Batch size: 16")
    print("  - Imagen: 640x640")

    dispositivo = 'cpu'
    try:
        import torch
        if torch.cuda.is_available():
            dispositivo = '0'
    except Exception:
        pass

    print(f"  - Dispositivo: {dispositivo}\n")

    # Corregir etiquetas antiguas con normalización incorrecta antes de entrenar.
    corregir_labels_antiguas('dataset', display_width=800, display_height=600)

    # Limpiar caches de etiquetas antiguas antes de entrenar
    cache_dir = os.path.join('dataset', 'labels')
    if os.path.isdir(cache_dir):
        for cache_file in Path(cache_dir).glob('*.cache'):
            cache_file.unlink()

    resultados = model.train(
        data=config_file,
        epochs=25,
        imgsz=640,
        batch=16,
        patience=20,
        device=dispositivo,
        project='results',
        name='yolo_training',
        exist_ok=True,
        plots=True,
        save=True,
        verbose=True,
        workers=0
    )
    
    # Buscar el mejor modelo generado en cualquier carpeta (runs/... o results/...)
    encontrado = None
    for ruta in Path('.').glob('**/weights/best.pt'):
        encontrado = ruta
        break

    destino = Path('results') / 'yolo_training' / 'weights' / 'best.pt'
    if encontrado:
        # Asegurar directorios destino
        destino.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(encontrado, destino)
            modelo_guardado = destino
        except Exception:
            modelo_guardado = encontrado
    else:
        modelo_guardado = Path('results') / 'yolo_training' / 'weights' / 'best.pt'

    print("\n" + "=" * 60)
    print("ENTRENAMIENTO COMPLETADO")
    print("=" * 60)
    print(f"\nModelo guardado en: {modelo_guardado}")
    
    return resultados


if __name__ == '__main__':
    preparador = PrepararDataset()
    
    if preparador.ejecutar():
        print("\n¿Deseas entrenar el modelo YOLO ahora? (S/N): ", end="")
        respuesta = input().strip().lower()
        
        if respuesta == 's':
            entrenar_yolo()
        else:
            print("\nPara entrenar después, ejecuta: python train.py --train")
