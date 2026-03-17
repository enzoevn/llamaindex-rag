# Utilidades

Scripts de utilidad para mantenimiento y verificación del sistema.

## Scripts

### Verificación
- **check_system.py** - Verifica que todo el sistema esté configurado correctamente
- **check_qdrant.py** - Muestra información de colecciones en Qdrant
- **check_duplicates.py** - Analiza duplicados en colecciones de Qdrant

### Mantenimiento
- **clear_qdrant.py** - Limpia colecciones de Qdrant

### Análisis
- **compare_results.py** - Compara resultados de múltiples experimentos

### Testing de Hardware
- **test_cuda.py** - Verifica disponibilidad de CUDA/GPU
- **test_gpu_fastembed.py** - Prueba FastEmbed con GPU

## Uso

Desde la raíz del proyecto:

```bash
# Verificar sistema completo
python utils/check_system.py

# Ver info de Qdrant
python utils/check_qdrant.py

# Limpiar colección
python utils/clear_qdrant.py

# Comparar resultados
python utils/compare_results.py
```
