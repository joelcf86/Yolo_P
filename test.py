import cv2
import os
from pathlib import Path


def encontrar_mejor_modelo(default='results/yolo_training/weights/best.pt'):
    modelo = Path(default)
    if modelo.exists():
        return modelo
    for ruta in Path('results').glob('**/weights/best.pt'):
        return ruta
    return modelo


def probar_modelo_imagenes(carpeta_test='dataset/images/test', 
                            carpeta_salida='results/predictions'):
    """Prueba el modelo en imágenes del dataset de test"""
    
    base_dir = Path(__file__).resolve().parent
    carpeta_test = Path(carpeta_test)
    carpeta_salida = Path(carpeta_salida)
    if not carpeta_test.is_absolute():
        carpeta_test = base_dir / carpeta_test
    if not carpeta_salida.is_absolute():
        carpeta_salida = base_dir / carpeta_salida
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("⚠ YOLOv8 no está instalado: pip install ultralytics")
        return
    
    print("\n" + "=" * 60)
    print("PRUEBA DEL MODELO - IMÁGENES")
    print("=" * 60)
    
    ruta_modelo = encontrar_mejor_modelo()
    
    if not ruta_modelo.exists():
        print(f"⚠ Modelo no encontrado: {ruta_modelo}")
        print("Primero entrena el modelo con: python train.py")
        return
    
    print(f"\nCargando modelo: {ruta_modelo}")
    model = YOLO(str(ruta_modelo))
    
    os.makedirs(carpeta_salida, exist_ok=True)
    
    extensiones = {'.jpg', '.jpeg', '.png', '.bmp'}
    imagenes = [f for f in os.listdir(carpeta_test) 
               if os.path.splitext(f)[1].lower() in extensiones]
    
    if not imagenes:
        print(f"⚠ No se encontraron imágenes en {carpeta_test}")
        return
    
    print(f"\nProcesando {len(imagenes)} imágenes...\n")
    
    nombres_clases = getattr(model, 'names', None)
    if nombres_clases is None:
        nombres_clases = {0: 'Clase1', 1: 'Clase2'}
    
    estadisticas = {'total': 0}
    
    for idx, nombre_imagen in enumerate(imagenes):
        ruta_imagen = carpeta_test / nombre_imagen
        
        resultado = model.predict(str(ruta_imagen), conf=0.5)
        
        imagen = cv2.imread(str(ruta_imagen))
        if imagen is None:
            print(f"⚠ No se pudo leer la imagen: {ruta_imagen}")
            continue
        
        detecciones_totales = 0
        if resultado[0].boxes is not None:
            for box in resultado[0].boxes:
                clase_id = int(box.cls[0])
                confianza = float(box.conf[0])
                
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                clase_nombre = nombres_clases.get(clase_id, f'Clase{clase_id}')
                
                color = (0, 255, 0) if clase_id == 0 else (255, 0, 0)
                cv2.rectangle(imagen, (x1, y1), (x2, y2), color, 2)
                cv2.putText(imagen, f"{clase_nombre} {confianza:.2f}", 
                           (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                estadisticas.setdefault(clase_nombre, 0)
                estadisticas[clase_nombre] += 1
                detecciones_totales += 1
        
        estadisticas['total'] += detecciones_totales
        
        ruta_salida = carpeta_salida / f"detected_{nombre_imagen}"
        guardado = cv2.imwrite(str(ruta_salida), imagen)
        if not guardado:
            print(f"⚠ Error al guardar la predicción: {ruta_salida}")
        
        print(f"[{idx+1}/{len(imagenes)}] {nombre_imagen} - {detecciones_totales} detecciones -> {ruta_salida}")
    
    print("\n" + "=" * 60)
    print("ESTADÍSTICAS DE PRUEBA")
    print("=" * 60)
    for clase, cantidad in estadisticas.items():
        if clase == 'total':
            continue
        print(f"  {clase}: {cantidad} detecciones")
    print(f"  Total:  {estadisticas['total']} detecciones")
    print(f"\nResultados guardados en: {carpeta_salida}")
    print("=" * 60)


def inferencia_tiempo_real(ruta_modelo='results/yolo_training/weights/best.pt'):
    """Realiza inferencia en tiempo real con la webcam"""
    
    try:
        from ultralytics import YOLO
    except ImportError:
        print("⚠ YOLOv8 no está instalado: pip install ultralytics")
        return
    
    print("\n" + "=" * 60)
    print("INFERENCIA EN TIEMPO REAL")
    print("=" * 60)
    
    ruta_modelo = encontrar_mejor_modelo(ruta_modelo)
    if not ruta_modelo.exists():
        print(f"⚠ Modelo no encontrado: {ruta_modelo}")
        return
    
    print(f"Cargando modelo: {ruta_modelo}")
    model = YOLO(str(ruta_modelo))
    
    print("Abriendo cámara...")
    camara = cv2.VideoCapture(0)
    
    if not camara.isOpened():
        print("⚠ No se pudo abrir la cámara")
        return
    
    nombres_clases = getattr(model, 'names', None)
    if nombres_clases is None:
        nombres_clases = {0: 'Clase1', 1: 'Clase2'}

    print("\nPresiona 'Q' para salir\n")
    print("=" * 60)
    
    while True:
        ret, frame = camara.read()
        if not ret:
            print("Error al leer frame")
            break
        
        frame = cv2.flip(frame, 1)
        
        resultado = model.predict(frame, conf=0.5, verbose=False)
        
        detecciones = 0
        if resultado[0].boxes is not None:
            for box in resultado[0].boxes:
                clase_id = int(box.cls[0])
                confianza = float(box.conf[0])
                
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                clase_nombre = nombres_clases.get(clase_id, f'Clase{clase_id}')
                
                color = (0, 255, 0) if clase_id == 0 else (255, 0, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{clase_nombre} {confianza:.2f}", 
                           (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                detecciones += 1
        
        cv2.putText(frame, f"Detecciones: {detecciones}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Presiona Q para salir", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        cv2.imshow('Inferencia YOLO', frame)
        
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('q') or tecla == ord('Q'):
            break
    
    camara.release()
    cv2.destroyAllWindows()
    print("\nInferencia finalizada")


if __name__ == '__main__':
    import sys
    
    print("\n" + "=" * 60)
    print("PRUEBA DEL MODELO YOLO")
    print("=" * 60)
    print("\nOpciones:")
    print("  1. Probar en imágenes del dataset")
    print("  2. Inferencia en tiempo real (webcam)")
    print("  3. Salir")
    print("\nSelecciona una opción (1-3): ", end="")
    
    opcion = input().strip()
    
    if opcion == '1':
        probar_modelo_imagenes()
    elif opcion == '2':
        inferencia_tiempo_real()
    elif opcion == '3':
        print("Adiós")
    else:
        print("Opción no válida")
