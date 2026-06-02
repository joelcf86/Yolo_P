#!/usr/bin/env python3
import os
import shutil
from pathlib import Path


def eliminar_ruta(ruta):
    ruta_path = Path(ruta)
    if ruta_path.exists():
        if ruta_path.is_dir():
            shutil.rmtree(ruta_path)
        else:
            ruta_path.unlink()
        print(f"✓ Eliminado: {ruta}")


def limpiar_datos_generados():
    print("\n=== LIMPIANDO DATOS GENERADOS ===")
    rutas = [
        'data_augmented',
        'dataset',
        'results',
        'runs',
        'weights'
    ]

    for ruta in rutas:
        eliminar_ruta(ruta)

    print("\n✅ Se eliminaron los datos generados.")


def confirmar_mensaje(mensaje):
    respuesta = input(f"{mensaje} (S/N): ").strip().lower()
    return respuesta == 's'


def main():
    print("\n=== REINICIAR ENTRENAMIENTO Y ETIQUETADO ===")

    if not confirmar_mensaje("Esto borrará los datos generados. ¿Continuar?"):
        print("Operación cancelada.")
        return

    limpiar_datos_generados()

    print("\nReconstruyendo la estructura de carpetas...")
    os.system('python setup.py')

    if os.path.exists('data_labeled/images') and os.listdir('data_labeled/images'):
        if confirmar_mensaje("Ya existen etiquetas previas. ¿Deseas borrarlas y comenzar el etiquetado desde cero?"):
            eliminar_ruta('data_labeled/images')
            eliminar_ruta('data_labeled/labels')
            os.makedirs('data_labeled/images', exist_ok=True)
            os.makedirs('data_labeled/labels', exist_ok=True)

    if not os.path.exists('data_labeled/images') or not os.listdir('data_labeled/images'):
        print("\nIniciando etiquetado interactivo...")
        os.system('python labelador.py')
    else:
        print("\nSe conservaron las etiquetas existentes.")

    if os.path.exists('data_labeled/images') and os.listdir('data_labeled/images'):
        print("\nGenerando datos aumentados...")
        os.system('python augment.py')

        print("\nIniciando entrenamiento...")
        os.system('python train.py')
    else:
        print("\nNo hay imágenes etiquetadas para continuar con aumento y entrenamiento.")

    print("\nReinicio completado.")


if __name__ == '__main__':
    main()
