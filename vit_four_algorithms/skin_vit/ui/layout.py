"""Phần trình bày dùng chung, không thay đổi luồng suy luận hay huấn luyện."""

from html import escape

from ..config import ALGORITHMS, CLASS_NAMES, LABELS


HEADER_HTML = f"""
<header class="medical-header">
  <div class="brand-bar">
    <div class="brand">
      <div class="brand-icon" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none"><path d="M12 3 20 6v6c0 4.2-4.4 7.4-8 9-3.6-1.6-8-4.8-8-9V6l8-3Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/><path d="M12 8v8M8 12h8" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
      </div>
      <div><div class="brand-name">DERMA<span>ViT</span></div><span class="brand-caption">NGHIÊN CỨU HÌNH ẢNH DA</span></div>
    </div>
    <div class="brand-meta"><span class="local-badge">Xử lý trên máy</span><span class="research-badge">Ứng dụng nghiên cứu</span></div>
  </div>
  <div class="hero-intro">
    <div class="hero-copy"><div class="eyebrow">KHÔNG GIAN PHÂN TÍCH HÌNH ẢNH</div>
      <h1>Phân tích tổn thương da</h1><p>Phân tích hình ảnh, đối chiếu kết quả và quản lý mô hình trong một không gian.</p>
    </div>
    <div class="header-stats"><div class="header-stat"><strong>{len(LABELS)}</strong><span>Nhóm tổn thương</span></div>
      <div class="header-stat"><strong>{len(ALGORITHMS)}</strong><span>Thuật toán đối chiếu</span></div></div>
  </div>
</header>
"""

EMPTY_RESULT = """
<div class="result-placeholder">
  <span class="result-symbol" aria-hidden="true">+</span>
  <h3>Chưa có kết quả phân tích</h3>
  <p>Tải ảnh tổn thương da và chọn Phân tích ảnh.<br>Kết quả cùng xác suất các lớp sẽ hiển thị tại đây.</p>
</div>
"""


def card_heading(number, title, description):
    return (f'<div class="card-heading"><span class="step-number">{escape(number)}</span>'
            f'<div><h2>{escape(title)}</h2><p>{escape(description)}</p></div></div>')


def section_intro(eyebrow, title, description):
    return (f'<div class="section-intro"><div class="eyebrow">{escape(eyebrow)}</div>'
            f'<h2>{escape(title)}</h2><p>{escape(description)}</p></div>')


WORKFLOW_HTML = '<div class="workflow-grid">' + "".join(
    f'<article class="workflow-step"><span>{number}</span><h3>{title}</h3><p>{description}</p></article>'
    for number, title, description in (
        ("01", "Chuẩn bị ảnh", "Ảnh được chuyển về RGB và chuẩn hóa cùng một quy trình."),
        ("02", "Trích đặc trưng", "ViT-B/16 cố định tạo vector 768 đặc trưng cho mỗi ảnh."),
        ("03", "Đối chiếu mô hình", "DT, kNN, SVM và ANN phân loại trên cùng bộ đặc trưng."),
        ("04", "Đọc kết quả", "Xem xác suất theo lớp và báo cáo của phiên bản đang dùng."),
    )
) + '</div>'

CLASS_CARDS_HTML = '<div class="class-grid">' + "".join(
    f'<article class="class-item"><span class="class-code">{escape(label.upper())}</span>'
    f'<h3>{escape(CLASS_NAMES[label])}</h3></article>' for label in LABELS
) + '</div>'

FOOTER_HTML = """
<footer class="app-footer"><span><strong>DERMAViT</strong> · Nghiên cứu phân loại hình ảnh da</span>
<span>ViT · Decision Tree · kNN · SVM · ANN</span></footer>
"""
