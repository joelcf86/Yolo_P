import cv2
import os
import numpy as np
from pathlib import Path


class EtiquetadorVisual:
    def __init__(self, carpeta_entrada='data_raw', carpeta_salida_img='data_labeled/images', 
                 carpeta_salida_label='data_labeled/labels'):
        self.carpeta_entrada = carpeta_entrada
        self.carpeta_salida_img = carpeta_salida_img
        self.carpeta_salida_label = carpeta_salida_label
        self.clases = ['Perro', 'Gato']
        self.clase_actual = 0
        self.imagenes = []
        self.indice_actual = 0
        self.drawing = False
        self.start_x, self.start_y = 0, 0
        self.boxes = []
        self.frame_original = None
        self.frame_dibujo = None
        
        self.cargar_imagenes()
    
    def cargar_imagenes(self):
        """Carga todas las imágenes de la carpeta de entrada"""
        extensiones = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        self.imagenes = [f for f in os.listdir(self.carpeta_entrada) 
                         if os.path.splitext(f)[1].lower() in extensiones]
        self.imagenes.sort()
        
        if not self.imagenes:
            print(f"No se encontraron imágenes en {self.carpeta_entrada}")
            exit(1)
        
        print(f"Se encontraron {len(self.imagenes)} imágenes")
    
    def mouse_callback(self, event, x, y, flags, param):
        """Callback para eventos del mouse"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_x, self.start_y = x, y
        
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.frame_dibujo = self.frame_original.copy()
            self.dibujar_boxes()
            cv2.rectangle(self.frame_dibujo, (self.start_x, self.start_y), (x, y), (0, 255, 0), 2)
            cv2.imshow('Etiquetador', self.frame_dibujo)
        
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            x1, y1 = min(self.start_x, x), min(self.start_y, y)
            x2, y2 = max(self.start_x, x), max(self.start_y, y)
            
            if (x2 - x1) > 10 and (y2 - y1) > 10:
                self.boxes.append({
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    'clase': self.clase_actual
                })
                print(f"  → Box añadido: {self.clases[self.clase_actual]}")
            
            self.frame_dibujo = self.frame_original.copy()
            self.dibujar_boxes()
            cv2.imshow('Etiquetador', self.frame_dibujo)
    
    def dibujar_boxes(self):
        """Dibuja todos los boxes etiquetados"""
        for box in self.boxes:
            color = (0, 255, 0) if box['clase'] == 0 else (255, 0, 0)
            cv2.rectangle(self.frame_dibujo, (box['x1'], box['y1']), 
                         (box['x2'], box['y2']), color, 2)
            cv2.putText(self.frame_dibujo, self.clases[box['clase']], 
                       (box['x1'], box['y1'] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def convertir_a_formato_yolo(self, imagen_path):
        """Convierte coordenadas a formato YOLO normalizado"""
        img = cv2.imread(imagen_path)
        height, width = img.shape[:2]
        
        lineas_yolo = []
        for box in self.boxes:
            x_center = ((box['x1'] + box['x2']) / 2) / width
            y_center = ((box['y1'] + box['y2']) / 2) / height
            box_width = (box['x2'] - box['x1']) / width
            box_height = (box['y2'] - box['y1']) / height
            
            lineas_yolo.append(f"{box['clase']} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}")
        
        return lineas_yolo
    
    def guardar_etiquetas(self, nombre_imagen):
        """Guarda las etiquetas en formato YOLO"""
        nombre_base = os.path.splitext(nombre_imagen)[0]
        
        imagen_path = os.path.join(self.carpeta_entrada, nombre_imagen)
        lineas_yolo = self.convertir_a_formato_yolo(imagen_path)
        
        archivo_etiqueta = os.path.join(self.carpeta_salida_label, f"{nombre_base}.txt")
        with open(archivo_etiqueta, 'w') as f:
            f.write('\n'.join(lineas_yolo))
        
        imagen_salida = os.path.join(self.carpeta_salida_img, nombre_imagen)
        img = cv2.imread(imagen_path)
        cv2.imwrite(imagen_salida, img)
        
        print(f"✓ Guardado: {nombre_base} ({len(self.boxes)} boxes)")
    
    def mostrar_controles(self):
        """Muestra los controles disponibles"""
        print("\n" + "=" * 60)
        print(f"IMAGEN {self.indice_actual + 1}/{len(self.imagenes)}")
        print("=" * 60)
        print(f"Clase actual: {self.clases[self.clase_actual]}")
        print("\nControles:")
        print("  Click+Drag  → Dibujar bounding box")
        print("  '1'         → Cambiar a Clase1 (Verde)")
        print("  '2'         → Cambiar a Clase2 (Azul)")
        print("  'C'         → Limpiar todos los boxes de esta imagen")
        print("  'S'         → Guardar y siguiente imagen")
        print("  'B'         → Imagen anterior")
        print("  'D'         → Borrar el último box")
        print("  'Q'         → Salir sin guardar")
        print("=" * 60)
    
    def procesar_imagen_actual(self):
        """Procesa la imagen actual"""
        nombre_imagen = self.imagenes[self.indice_actual]
        ruta_imagen = os.path.join(self.carpeta_entrada, nombre_imagen)
        
        self.frame_original = cv2.imread(ruta_imagen)
        if self.frame_original is None:
            print(f"Error: No se pudo cargar {nombre_imagen}")
            return False
        
        self.frame_dibujo = self.frame_original.copy()
        self.boxes = []
        
        cv2.namedWindow('Etiquetador', cv2.WINDOW_NORMAL)
        cv2.setMouseCallback('Etiquetador', self.mouse_callback)
        
        self.mostrar_controles()
        cv2.imshow('Etiquetador', self.frame_dibujo)
        
        while True:
            tecla = cv2.waitKey(0) & 0xFF
            
            if tecla == ord('1'):
                self.clase_actual = 0
                print(f"Clase actual: {self.clases[self.clase_actual]}")
            
            elif tecla == ord('2'):
                self.clase_actual = 1
                print(f"Clase actual: {self.clases[self.clase_actual]}")
            
            elif tecla == ord('c') or tecla == ord('C'):
                self.boxes = []
                self.frame_dibujo = self.frame_original.copy()
                cv2.imshow('Etiquetador', self.frame_dibujo)
                print("Boxes limpiados")
            
            elif tecla == ord('d') or tecla == ord('D'):
                if self.boxes:
                    self.boxes.pop()
                    self.frame_dibujo = self.frame_original.copy()
                    self.dibujar_boxes()
                    cv2.imshow('Etiquetador', self.frame_dibujo)
                    print("Último box removido")
            
            elif tecla == ord('s') or tecla == ord('S'):
                self.guardar_etiquetas(nombre_imagen)
                return True
            
            elif tecla == ord('b') or tecla == ord('B'):
                return False
            
            elif tecla == ord('q') or tecla == ord('Q'):
                cv2.destroyAllWindows()
                print("\nEtiquetado cancelado")
                exit(0)
    
    def ejecutar(self):
        """Ejecuta el etiquetador"""
        print("\n" + "=" * 60)
        print("ETIQUETADOR VISUAL YOLO - 2 CLASES")
        print("=" * 60)
        
        while self.indice_actual < len(self.imagenes):
            if self.procesar_imagen_actual():
                self.indice_actual += 1
            else:
                self.indice_actual = max(0, self.indice_actual - 1)
        
        cv2.destroyAllWindows()
        print("\n" + "=" * 60)
        print("ETIQUETADO COMPLETADO")
        print(f"Total de imágenes etiquetadas: {len(self.imagenes)}")
        print("=" * 60)


if __name__ == '__main__':
    etiquetador = EtiquetadorVisual()
    etiquetador.ejecutar()
