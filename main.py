#!/usr/bin/env python3
"""
Sistema Completo de Entrenamiento YOLO v8
Pipeline: Etiquetar → Aumentar → Entrenar → Probar
"""

import os
import sys
from pathlib import Path


def encontrar_mejor_modelo(base_dir='results', nombre='yolo_training'):
    base = Path(base_dir)
    modelo_estable = base / nombre / 'weights' / 'best.pt'
    if modelo_estable.exists():
        return str(modelo_estable)

    for ruta in base.glob('**/weights/best.pt'):
        return str(ruta)

    return None


def mostrar_menu_principal():
    """Muestra el menú principal del sistema"""
    print("\n" + "=" * 70)
    print("🤖 SISTEMA DE ENTRENAMIENTO YOLO v8")
    print("=" * 70)
    print("\nOpciones disponibles:\n")
    print("  1. 📁 Crear estructura de carpetas (PRIMERO)")
    print("  2. 🏷️  Etiquetador visual interactivo (2 clases)")
    print("  3. 🔄 Generar datos aumentados (auto-etiquetado)")
    print("  4. 🚂 Entrenar modelo YOLO")
    print("  5. 🧪 Probar modelo (imágenes o webcam)")
    print("  6. 📖 Ver instrucciones")
    print("  7. ♻️  Limpiar datos y reiniciar etiquetado/entrenamiento")
    print("  8. 🚪 Salir\n")
    print("=" * 70)
    
    opcion = input("Selecciona una opción (1-7): ").strip()
    return opcion

import cv2
import numpy as np


def nothing(x):
    pass


def obtener_patron(approx, area, perimetro):
    lados = len(approx)
    if lados == 3:
        return "Triángulo"
    if lados == 4:
        x, y, w, h = cv2.boundingRect(approx)
        razon = float(w) / h if h != 0 else 0
        return "Cuadrado" if 0.85 <= razon <= 1.15 else "Rectángulo"
    if lados == 5:
        return "Pentágono"
    if lados == 6:
        return "Hexágono"

    if perimetro != 0:
        circularidad = 4 * np.pi * area / (perimetro * perimetro)
        if circularidad > 0.75:
            return "Círculo"
    return "Polígono"


def crear_ventana_calibracion():
    cv2.namedWindow('Calibración', cv2.WINDOW_NORMAL)
    cv2.createTrackbar('LH', 'Calibración', 0, 179, nothing)
    cv2.createTrackbar('UH', 'Calibración', 179, 179, nothing)
    cv2.createTrackbar('LS', 'Calibración', 0, 255, nothing)
    cv2.createTrackbar('US', 'Calibración', 255, 255, nothing)
    cv2.createTrackbar('LV', 'Calibración', 0, 255, nothing)
    cv2.createTrackbar('UV', 'Calibración', 255, 255, nothing)


def leer_rangos_calibracion():
    lh = cv2.getTrackbarPos('LH', 'Calibración')
    ls = cv2.getTrackbarPos('LS', 'Calibración')
    lv = cv2.getTrackbarPos('LV', 'Calibración')
    uh = cv2.getTrackbarPos('UH', 'Calibración')
    us = cv2.getTrackbarPos('US', 'Calibración')
    uv = cv2.getTrackbarPos('UV', 'Calibración')
    lower = np.array([lh, ls, lv])
    upper = np.array([uh, us, uv])
    return lower, upper


MIN_AREA = 2500
MAX_AREA = 12000

FONT_SCALE = 0.5
FONT_THICKNESS = 1


def dibujar_contornos_y_formas(frame, mask, etiqueta, color, min_area=MIN_AREA, max_area=MAX_AREA):
    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detecciones = []

    for c in contornos:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue

        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        x, y, w, h = cv2.boundingRect(approx)

        if len(approx) != 4:
            continue

        razon = float(w) / h if h != 0 else 0
        if not 0.90 <= razon <= 1.10:
            continue

        rect = cv2.minAreaRect(c)
        angle = rect[2]
        if rect[1][0] < rect[1][1]:
            angle += 90
        if abs(angle) < 10:
            orientacion = "Horizontal"
        elif abs(abs(angle) - 90) < 10:
            orientacion = "Vertical"
        else:
            orientacion = f"Rot {int(angle)}°"

        momentos = cv2.moments(c)
        if momentos['m00'] != 0:
            cx = int(momentos['m10'] / momentos['m00'])
            cy = int(momentos['m01'] / momentos['m00'])
        else:
            cx, cy = 0, 0

        detecciones.append({
            'rect': (x, y, w, h),
            'centro': (cx, cy),
            'orientacion': orientacion,
            'color': color,
            'etiqueta': etiqueta,
            'area': area
        })

    for d in detecciones:
        x, y, w, h = d['rect']
        cx, cy = d['centro']
        orientacion = d['orientacion']

        cv2.rectangle(frame, (x, y), (x + w, y + h), d['color'], 2)
        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)
        cv2.putText(frame, f'{d["etiqueta"]}', (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, d['color'], FONT_THICKNESS)
        cv2.putText(frame, f'Cubo 3x3', (x, y - 12), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, d['color'], FONT_THICKNESS)
        cv2.putText(frame, f'{orientacion}', (x, y + h + 16), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, d['color'], FONT_THICKNESS)
        cv2.putText(frame, f'({cx},{cy})', (x, y + h + 32), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, d['color'], FONT_THICKNESS)

    detecciones.sort(key=lambda item: (item['centro'][0], item['centro'][1]))
    for i, d1 in enumerate(detecciones):
        cx1, cy1 = d1['centro']
        x1, y1, w1, h1 = d1['rect']
        for d2 in detecciones[i + 1:]:
            cx2, cy2 = d2['centro']
            x2, y2, w2, h2 = d2['rect']
            if abs(cx1 - cx2) < w1 * 0.4 and cy2 > cy1 and cy2 - cy1 < h1 * 3:
                cv2.line(frame, (cx1, cy1), (cx2, cy2), (255, 255, 0), 2)
                cv2.putText(frame, 'Abajo', (cx1, (cy1 + cy2) // 2), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (255, 255, 0), FONT_THICKNESS)
                break


def main_camara():
    camara = cv2.VideoCapture(0)
    if not camara.isOpened():
        print('Error: no se pudo abrir la cámara.')
        return

    crear_ventana_calibracion()

    colores = {
        'Rojo': ([0, 120, 70], [10, 255, 255]),
        'Rojo2': ([170, 120, 70], [179, 255, 255]),
        'Verde': ([36, 50, 70], [89, 255, 255]),
        'Azul': ([90, 50, 70], [128, 255, 255]),
        'Amarillo': ([15, 100, 100], [35, 255, 255])
    }

    kernel = np.ones((5, 5), np.uint8)

    while True:
        ret, frame = camara.read()
        if not ret:
            print('Error: no se pudo leer el frame de la cámara.')
            break

        frame = cv2.flip(frame, 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        for etiqueta, (lower, upper) in colores.items():
            lower = np.array(lower, dtype=np.uint8)
            upper = np.array(upper, dtype=np.uint8)
            mask = cv2.inRange(hsv, lower, upper)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            color_bgr = (0, 0, 255) if 'Rojo' in etiqueta else (0, 255, 0) if etiqueta == 'Verde' else (255, 0, 0) if etiqueta == 'Azul' else (0, 255, 255)
            dibujar_contornos_y_formas(frame, mask, etiqueta.replace('2', ''), color_bgr)

        lower_cal, upper_cal = leer_rangos_calibracion()
        mask_cal = cv2.inRange(hsv, lower_cal, upper_cal)
        mask_cal = cv2.morphologyEx(mask_cal, cv2.MORPH_OPEN, kernel)
        mask_cal = cv2.morphologyEx(mask_cal, cv2.MORPH_CLOSE, kernel)
        dibujar_contornos_y_formas(frame, mask_cal, 'Calibración', (255, 255, 255))

        cv2.putText(frame, 'Presiona q para salir', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow('Webcam - Deteccion de Colores y Objetos', frame)
        cv2.imshow('Máscara de Calibración', mask_cal)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('q'):
            break

    camara.release()
    cv2.destroyAllWindows()

def ejecutar_opcion(opcion):
    """Ejecuta la opción seleccionada"""
    
    if opcion == '1':
        print("\nEjecutando: python setup.py\n")
        os.system('python setup.py')
    
    elif opcion == '2':
        if not os.path.exists('data_raw'):
            print("\n⚠️  Primero crea la estructura con la opción 1")
            return
        
        if not os.listdir('data_raw'):
            print("\n⚠️  Coloca imágenes en la carpeta 'data_raw' primero")
            return
        
        print("\nEjecutando: python labelador.py\n")
        os.system('python labelador.py')
    
    elif opcion == '3':
        if not os.path.exists('data_labeled/images'):
            print("\n⚠️  Primero etiqueta imágenes con la opción 2")
            return
        
        imagenes = os.listdir('data_labeled/images') if os.path.exists('data_labeled/images') else []
        if not imagenes:
            print("\n⚠️  No hay imágenes etiquetadas")
            return
        
        print("\nEjecutando: python augment.py\n")
        os.system('python augment.py')
    
    elif opcion == '4':
        if not os.path.exists('data_augmented/images'):
            print("\n⚠️  Primero genera datos aumentados con la opción 3")
            return
        
        imagenes = os.listdir('data_augmented/images') if os.path.exists('data_augmented/images') else []
        if not imagenes:
            print("\n⚠️  No hay datos aumentados")
            return
        
        print("\nEjecutando: python train.py\n")
        os.system('python train.py')
    
    elif opcion == '5':
        modelo = encontrar_mejor_modelo('results', 'yolo_training')
        if modelo is None:
            print("\n⚠️  Primero entrena el modelo con la opción 4")
            return
        
        print(f"\nModelo detectado: {modelo}")
        print("Ejecutando: python test.py\n")
        os.system('python test.py')
    
    elif opcion == '6':
        mostrar_instrucciones()
    
    elif opcion == '7':
        print("\nEjecutando: python reiniciar_entrenamiento.py\n")
        os.system('python reiniciar_entrenamiento.py')
    
    elif opcion == '8':
        print("\n👋 ¡Hasta luego!\n")
        sys.exit(0)
    
    else:
        print("\n❌ Opción no válida. Intenta de nuevo.")


def mostrar_instrucciones():
    """Muestra instrucciones detalladas"""
    print("\n" + "=" * 70)
    print("📖 INSTRUCCIONES PASO A PASO")
    print("=" * 70)
    
    instrucciones = """
1️⃣  PREPARAR ESTRUCTURA
    • Ejecuta: python main.py → Opción 1
    • Crea todas las carpetas necesarias
    
2️⃣  COPIAR IMÁGENES
    • Coloca tus imágenes en: data_raw/
    • Formatos soportados: jpg, png, bmp
    
3️⃣  ETIQUETAR IMÁGENES
    • Ejecuta: python main.py → Opción 2
    • Dibuja boxes alrededor de objetos
    • Controles:
      - Click+Drag: Dibujar box
      - 1: Clase1 (Verde)
      - 2: Clase2 (Azul)
      - C: Limpiar boxes
      - D: Borrar último box
      - S: Guardar y siguiente
      - Q: Salir
    • Guarda en: data_labeled/
    
4️⃣  GENERAR DATOS AUMENTADOS
    • Ejecuta: python main.py → Opción 3
    • Crea 5 variaciones por imagen:
      - Rotaciones
      - Volteos
      - Brillo
      - Ruido
      - Desenfoque
      - Contraste
    • Auto-etiqueta según clase original
    • Guarda en: data_augmented/
    
5️⃣  ENTRENAR MODELO
    • Ejecuta: python main.py → Opción 4
    • Divide dataset:
      - Train: 70%
      - Val: 15%
      - Test: 15%
    • Entrena YOLOv8n por 25 épocas
    • Guarda en: results/yolo_training/weights/best.pt
    • ⏱️  Toma ~2-4 horas en CPU
    
6️⃣  PROBAR MODELO
    • Ejecuta: python main.py → Opción 5
    • Opciones:
      1. Probar en imágenes de test
      2. Inferencia en tiempo real (webcam)
    
📊 RECOMENDACIONES:
    • Mínimo: 50 imágenes por clase
    • Ideal: 200+ imágenes por clase
    • Distribuye bien entre clases
    • Toma fotos desde ángulos diferentes
    • Variación de iluminación
    
⚠️  REQUISITOS:
    • pip install ultralytics opencv-python numpy
    
📁 CARPETAS IMPORTANTES:
    data_raw/           → Tus imágenes originales
    data_labeled/       → Imágenes etiquetadas
    data_augmented/     → Imágenes aumentadas
    dataset/            → Dataset final (train/val/test)
    results/            → Modelo y predicciones
    
💾 CONFIGURACIÓN:
    • Edita setup.py para cambiar rutas
    • Edita train.py para cambiar parámetros de entrenamiento
    • Edita augment.py para cambiar tipos de aumentaciones
    
🎯 FLUJO COMPLETO:
    main.py (1) → labelador.py (2) → augment.py (3) 
    → train.py (4) → test.py (5)
    """
    
    print(instrucciones)
    print("=" * 70)


def main():
    """Función principal"""
    while True:
        opcion = mostrar_menu_principal()
        ejecutar_opcion(opcion)
        
        if opcion not in ['1', '2', '3', '4', '5', '6', '7']:
            input("\nPresiona Enter para continuar...")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Programa interrumpido por el usuario")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)
