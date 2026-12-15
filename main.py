import numpy as np
import matplotlib.pyplot as plt


def get_polygon_signed_area(vertices):
    """Возвращает удвоенную знаковую площадь для определения направления обхода (CCW/CW)."""
    area = 0.0
    n = len(vertices)
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        area += (x1 * y2 - x2 * y1)
    return area


def is_convex_polygon(vertices, eps=1e-9):
    """Проверяет, является ли многоугольник выпуклым."""
    n = len(vertices)
    if n < 3:
        return False

    sign = 0
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        x3, y3 = vertices[(i + 2) % n]

        dx1, dy1 = x2 - x1, y2 - y1
        dx2, dy2 = x3 - x2, y3 - y2
        cross = dx1 * dy2 - dy1 * dx2

        if abs(cross) > eps:
            current_sign = 1 if cross > 0 else -1
            if sign == 0:
                sign = current_sign
            elif current_sign != sign:
                return False

    return sign != 0


def is_inside(point, edge_start, edge_end, ccw=True):
    """Проверяет, лежит ли точка в видимой полуплоскости относительно ребра отсекателя."""
    px, py = point
    x1, y1 = edge_start
    x2, y2 = edge_end
    cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
    return cross >= 0 if ccw else cross <= 0


def compute_intersection(p1, p2, q1, q2):
    """Находит точку пересечения прямой (p1, p2) с прямой (q1, q2)."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return p2
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    ix = x1 + t * (x2 - x1)
    iy = y1 + t * (y2 - y1)
    return (ix, iy)


def sutherland_hodgman_clip(subject_polygon, clip_window):
    """Отсекает произвольный многоугольник выпуклым окном по алгоритму Сазерленда — Ходжмана."""
    if not is_convex_polygon(clip_window):
        print("Предупреждение: отсекающее окно не является выпуклым! Результат может быть неточным.")

    output_list = list(subject_polygon)
    ccw = get_polygon_signed_area(clip_window) > 0
    num_clip_edges = len(clip_window)

    for i in range(num_clip_edges):
        edge_start = clip_window[i]
        edge_end = clip_window[(i + 1) % num_clip_edges]
        input_list = output_list
        output_list = []

        if not input_list:
            break

        s = input_list[-1]
        for e in input_list:
            if is_inside(e, edge_start, edge_end, ccw):
                if not is_inside(s, edge_start, edge_end, ccw):
                    output_list.append(compute_intersection(s, e, edge_start, edge_end))
                output_list.append(e)
            elif is_inside(s, edge_start, edge_end, ccw):
                output_list.append(compute_intersection(s, e, edge_start, edge_end))
            s = e

    return output_list


def set_pixel(canvas, x, y, color):
    """Записывает цвет пикселя в растровый буфер с проверкой границ."""
    h, w, _ = canvas.shape
    ix, iy = int(round(x)), int(round(y))
    if 0 <= ix < w and 0 <= iy < h:
        canvas[iy, ix] = color


def draw_line_bresenham8(canvas, p1, p2, color):
    """Растеризует отрезок по восьмисвязному алгоритму Брезенхэма."""
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    x2, y2 = int(round(p2[0])), int(round(p2[1]))
    x_err, y_err = 0, 0
    dx = x2 - x1
    dy = y2 - y1
    inc_x = 1 if dx > 0 else (-1 if dx < 0 else 0)
    inc_y = 1 if dy > 0 else (-1 if dy < 0 else 0)
    dx = abs(dx)
    dy = abs(dy)
    d = max(dx, dy)
    x, y = x1, y1
    set_pixel(canvas, x, y, color)
    for _ in range(d):
        x_err += dx
        y_err += dy
        if x_err >= d:
            x += inc_x
            x_err -= d
        if y_err >= d:
            y += inc_y
            y_err -= d
        set_pixel(canvas, x, y, color)


def draw_polygon_contour(canvas, vertices, color):
    """Выводит замкнутый контур многоугольника на растр."""
    n = len(vertices)
    if n < 2:
        return
    for i in range(n):
        draw_line_bresenham8(canvas, vertices[i], vertices[(i + 1) % n], color)


def scanline_fill_polygon(canvas, vertices, fill_color):
    """Закрашивает многоугольник построчным алгоритмом XY с полуинтервалом [y1, y2)."""
    n = len(vertices)
    if n < 3:
        return

    y_min = int(np.floor(min(p[1] for p in vertices)))
    y_max = int(np.ceil(max(p[1] for p in vertices)))

    for y in range(y_min, y_max + 1):
        intersections_x = []
        for i in range(n):
            x1, y1 = vertices[i]
            x2, y2 = vertices[(i + 1) % n]

            # Горизонтальные рёбра пропускаем
            if abs(y2 - y1) < 1e-9:
                continue

            if y1 > y2:
                x1, y1, x2, y2 = x2, y2, x1, y1

            # Полуинтервал [y1, y2) исключает двойной подсчёт в общих вершинах рёбер
            if y1 <= y < y2:
                x_intersect = x1 + (x2 - x1) * (y - y1) / (y2 - y1)
                intersections_x.append(x_intersect)

        intersections_x.sort()
        for j in range(0, len(intersections_x) - 1, 2):
            x_start = int(np.ceil(intersections_x[j]))
            x_end = int(np.floor(intersections_x[j + 1]))
            for x in range(x_start, x_end + 1):
                set_pixel(canvas, x, y, fill_color)


def main():
    WIDTH, HEIGHT = 400, 300
    BG_COLOR = [0.97, 0.97, 0.97]
    ORIG_POLY_COLOR = [0.75, 0.75, 0.75]
    WINDOW_COLOR = [0.15, 0.35, 0.85]
    FILL_COLOR = [0.25, 0.80, 0.45]
    CLIP_EDGE_COLOR = [0.85, 0.15, 0.20]

    subject_polygon = [
        (40, 150),
        (140, 20),
        (200, 110),
        (330, 30),
        (370, 180),
        (230, 280),
        (120, 240),
        (150, 170)
    ]

    clip_window = [
        (90, 70),
        (260, 50),
        (320, 150),
        (250, 250),
        (100, 220)
    ]

    clipped_polygon = sutherland_hodgman_clip(subject_polygon, clip_window)

    print("Вершины исходного многоугольника:", subject_polygon)
    print("Вершины отсекающего окна:", clip_window)
    print("Вершины результата отсечения:")
    for idx, pt in enumerate(clipped_polygon, 1):
        print(f"  R{idx}: ({pt[0]:.2f}, {pt[1]:.2f})")

    raster_clipped_only = np.full((HEIGHT, WIDTH, 3), BG_COLOR, dtype=np.float32)
    raster_filled = np.full((HEIGHT, WIDTH, 3), BG_COLOR, dtype=np.float32)

    # Левый растр: контуры
    draw_polygon_contour(raster_clipped_only, subject_polygon, ORIG_POLY_COLOR)
    draw_polygon_contour(raster_clipped_only, clip_window, WINDOW_COLOR)
    draw_polygon_contour(raster_clipped_only, clipped_polygon, CLIP_EDGE_COLOR)

    # Правый растр: исходный контур, контур отсечённого, заливка, затем окно поверх
    draw_polygon_contour(raster_filled, subject_polygon, ORIG_POLY_COLOR)
    draw_polygon_contour(raster_filled, clipped_polygon, CLIP_EDGE_COLOR)
    scanline_fill_polygon(raster_filled, clipped_polygon, FILL_COLOR)
    draw_polygon_contour(raster_filled, clip_window, WINDOW_COLOR)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].imshow(raster_clipped_only, origin='lower')
    axes[0].set_title("Результат отсечения на растре\n(серый — исходный, синий — окно, красный — отсечённый)")
    axes[0].set_xlabel("X (пиксели)")
    axes[0].set_ylabel("Y (пиксели)")

    axes[1].imshow(raster_filled, origin='lower')
    axes[1].set_title("Заливка результата отсечения\n(алгоритм построчного сканирования XY)")
    axes[1].set_xlabel("X (пиксели)")
    axes[1].set_ylabel("Y (пиксели)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()