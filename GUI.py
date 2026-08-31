import tkinter as tk
from tkinter import filedialog
import fitz  # PyMuPDF
import cv2
import numpy as np
from PIL import Image, ImageTk
import os


# ================= PDF TO IMAGE =================
def pdf_to_image(pdf_file):
    doc = fitz.open(pdf_file)
    page = doc[0]
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


# ================= MAIN PLAN EXTRACTION =================
def extract_main_plan(img):
    h, w, _ = img.shape
    right_cut = int(w * 0.75)
    bottom_cut = int(h * 0.80)
    top_cut = int(h * 0.05)
    left_cut = int(w * 0.03)

    main_plan = img[top_cut:bottom_cut, left_cut:right_cut]
    return main_plan


# ================= DETECT PLAN LAYOUT =================
def detect_layout(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=120,
                            minLineLength=150, maxLineGap=20)

    layout_img = img.copy()

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(layout_img, (x1, y1), (x2, y2), (120, 120, 120), 2)

    return layout_img, edges


# ================= DRAW FIRE PIPELINE =================
def draw_fire_pipeline(img, edges):
    pipeline_img = img.copy()
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        if cv2.contourArea(cnt) > 500:
            approx = cv2.approxPolyDP(cnt, 5, True)
            cv2.drawContours(pipeline_img, [approx], -1, (0, 0, 255), 3)

    return pipeline_img


# ================= RESIZE FUNCTION =================
def resize_for_display(img, max_width, max_height):
    h, w, _ = img.shape
    scale = min(max_width / w, max_height / h)
    return cv2.resize(img, (int(w * scale), int(h * scale)))


# ================= PROCESS PDF =================
def process_pdf(pdf_file):
    img = pdf_to_image(pdf_file)
    main_plan = extract_main_plan(img)
    layout_img, edges = detect_layout(main_plan)
    final_img = draw_fire_pipeline(layout_img, edges)
    return main_plan, final_img


# ================= GUI APP =================
def firefighting_gui_app():
    root = tk.Tk()
    root.title("🔥 Firefighting Pipeline Layout Viewer")
    root.state("zoomed")

    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()

    half_width = screen_w // 2 - 40
    max_height = screen_h - 120

    frame_top = tk.Frame(root, bg="black")
    frame_top.pack(fill="x")

    frame_images = tk.Frame(root, bg="black")
    frame_images.pack(fill="both", expand=True)

    label_left = tk.Label(frame_images, bg="black")
    label_left.pack(side="left", expand=True)

    label_right = tk.Label(frame_images, bg="black")
    label_right.pack(side="right", expand=True)

    title_left = tk.Label(frame_images, text="Original Layout", font=("Arial", 14, "bold"),
                          fg="white", bg="black")
    title_left.place(relx=0.25, y=50, anchor="center")

    title_right = tk.Label(frame_images, text="Firefighting Layout", font=("Arial", 14, "bold"),
                           fg="white", bg="black")
    title_right.place(relx=0.75, y=50, anchor="center")

    # -------- SELECT PDF BUTTON --------
    def select_pdf():
        pdf_file = filedialog.askopenfilename(
            title="Select Fire Layout PDF",
            filetypes=[("PDF Files", "*.pdf")]
        )
        if not pdf_file:
            return

        main_plan, final_img = process_pdf(pdf_file)

        left_img = resize_for_display(main_plan, half_width, max_height)
        right_img = resize_for_display(final_img, half_width, max_height)

        left_rgb = cv2.cvtColor(left_img, cv2.COLOR_BGR2RGB)
        right_rgb = cv2.cvtColor(right_img, cv2.COLOR_BGR2RGB)

        left_tk = ImageTk.PhotoImage(Image.fromarray(left_rgb))
        right_tk = ImageTk.PhotoImage(Image.fromarray(right_rgb))

        label_left.config(image=left_tk)
        label_right.config(image=right_tk)

        label_left.image = left_tk
        label_right.image = right_tk

    btn_select = tk.Button(frame_top, text="Select PDF File",
                           font=("Arial", 12, "bold"),
                           bg="red", fg="white",
                           command=select_pdf)
    btn_select.pack(padx=30, pady=10)

    root.mainloop()


# ================= RUN =================
if __name__ == "__main__":
    firefighting_gui_app()
