import os
import sys


def crear_estructura_carpetas():
    """
    Crea la estructura de carpetas necesaria para el entrenamiento YOLO
    """
    base_path = os.path.dirname(os.path.abspath(__file__))
    
    carpetas = {
        'data_raw': 'Imágenes originales sin etiquetar',
        'data_labeled': 'Imágenes etiquetadas',
        'data_labeled/images': 'Imágenes etiquetadas',
        'data_labeled/labels': 'Archivos TXT con etiquetas (formato YOLO)',
        'data_augmented': 'Imágenes aumentadas',
        'data_augmented/images': 'Imágenes aumentadas',
        'data_augmented/labels': 'Etiquetas aumentadas',
        'dataset': 'Dataset final dividido para entrenamiento',
        'dataset/images': 'Imágenes finales',
        'dataset/labels': 'Etiquetas finales',
        'dataset/images/train': 'Imágenes de entrenamiento',
        'dataset/images/val': 'Imágenes de validación',
        'dataset/images/test': 'Imágenes de prueba',
        'dataset/labels/train': 'Etiquetas de entrenamiento',
        'dataset/labels/val': 'Etiquetas de validación',
        'dataset/labels/test': 'Etiquetas de prueba',
        'models': 'Modelos entrenados',
        'weights': 'Pesos pre-entrenados',
        'results': 'Resultados de entrenamiento y pruebas',
        'logs': 'Logs de entrenamiento'
    }
    
    print("=" * 60)
    print("CREANDO ESTRUCTURA DE CARPETAS PARA YOLO")
    print("=" * 60)
    
    for carpeta, descripcion in carpetas.items():
        ruta_completa = os.path.join(base_path, carpeta)
        
        if not os.path.exists(ruta_completa):
            os.makedirs(ruta_completa)
            print(f"✓ Creada: {carpeta:<30} - {descripcion}")
        else:
            print(f"→ Existe: {carpeta:<30} - {descripcion}")
    
    crear_archivos_config(base_path)
    print("\n" + "=" * 60)
    print("ESTRUCTURA CREADA EXITOSAMENTE")
    print("=" * 60)
    print("\nSiguientes pasos:")
    print("1. Coloca tus imágenes en: data_raw/")
    print("2. Ejecuta: python labelador.py")
    print("3. Ejecuta: python augment.py")
    print("4. Ejecuta: python train.py")
    print("5. Ejecuta: python test.py")


def crear_archivos_config(base_path):
    """
    Crea archivos de configuración necesarios
    """
    
    config_yaml = """path: dataset
train: images/train
val: images/val
test: images/test

nc: 2
names: ['Clase1', 'Clase2']
"""
    
    config_file = os.path.join(base_path, 'dataset.yaml')
    if not os.path.exists(config_file):
        with open(config_file, 'w') as f:
            f.write(config_yaml)
        print(f"\n✓ Creado: dataset.yaml (configuración YOLO)")
    
    clases_txt = """Clase1
Clase2
"""
    
    clases_file = os.path.join(base_path, 'clases.txt')
    if not os.path.exists(clases_file):
        with open(clases_file, 'w') as f:
            f.write(clases_txt)
        print(f"✓ Creado: clases.txt (definición de clases)")


if __name__ == '__main__':
    crear_estructura_carpetas()
