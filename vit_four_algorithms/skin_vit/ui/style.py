"""Bảng màu và bố cục sáng cho không gian nghiên cứu ảnh da."""

import gradio as gr


def medical_theme():
    """Use the same readable palette under either OS color scheme."""
    colors = {
        "body_background_fill": "#f3f7fb", "body_text_color": "#23364b",
        "body_text_color_subdued": "#64768b", "background_fill_primary": "#ffffff",
        "background_fill_secondary": "#f5f8fc", "border_color_primary": "#dce6ef",
        "border_color_accent": "#2469d5", "border_color_accent_subdued": "#dce9fa",
        "block_background_fill": "#ffffff", "block_border_color": "#dce6ef",
        "block_label_background_fill": "transparent", "block_label_border_color": "transparent",
        "block_label_text_color": "#38516b", "block_title_background_fill": "transparent",
        "block_title_border_color": "transparent", "block_title_text_color": "#23364b",
        "panel_background_fill": "#ffffff", "panel_border_color": "#dce6ef",
        "input_background_fill": "#ffffff", "input_background_fill_focus": "#ffffff",
        "input_background_fill_hover": "#f8fbff", "input_border_color": "#d3dfea",
        "input_border_color_focus": "#2469d5", "input_border_color_hover": "#a9c3e0",
        "input_placeholder_color": "#7c8da0", "checkbox_border_color": "#c8d7e6",
        "checkbox_border_color_selected": "#2469d5", "checkbox_label_background_fill": "#ffffff",
        "checkbox_label_background_fill_hover": "#f4f8ff", "checkbox_label_background_fill_selected": "#edf4ff",
        "checkbox_label_border_color": "#dce6ef", "checkbox_label_border_color_selected": "#8db3ed",
        "table_text_color": "#34495e", "table_border_color": "#e1e9f1",
        "table_even_background_fill": "#f7faff", "table_odd_background_fill": "#ffffff",
        "table_row_focus": "#edf4ff", "button_primary_background_fill": "#2469d5",
        "button_primary_background_fill_hover": "#1756ba", "button_primary_border_color": "#2469d5",
        "button_primary_border_color_hover": "#1756ba", "button_primary_text_color": "#ffffff",
        "button_primary_text_color_hover": "#ffffff", "button_secondary_background_fill": "#ffffff",
        "button_secondary_background_fill_hover": "#f1f6fc", "button_secondary_border_color": "#d4e0ec",
        "button_secondary_border_color_hover": "#b1c7df", "button_secondary_text_color": "#3c5671",
        "button_secondary_text_color_hover": "#1c58ad", "link_text_color": "#2469d5",
        "link_text_color_hover": "#1756ba", "code_background_fill": "#eff4fa",
        "error_background_fill": "#fff4f4", "error_border_color": "#efcaca",
    }
    values = {key: value for name, value in colors.items() for key in (name, name + "_dark")}
    return gr.themes.Soft(
        primary_hue="blue", secondary_hue="teal", neutral_hue="slate",
        font=["Segoe UI", "Arial", "sans-serif"],
    ).set(
        **values, body_text_size="14px", input_text_size="14px", input_radius="10px",
        block_label_padding="0 0 8px 0", block_label_margin="0", block_label_radius="0",
        block_label_border_width="0", block_label_border_width_dark="0",
        block_label_text_size="13px", block_label_text_weight="600",
        block_title_text_size="14px", block_title_text_weight="600", table_radius="10px",
    )


CSS = """
body, .dark {background: #f3f7fb !important; color: #23364b; color-scheme: light !important;}
.gradio-container {
    width: 100% !important; max-width: 1240px !important; min-width: 0 !important;
    box-sizing: border-box !important; margin: 0 auto !important;
    padding: clamp(12px, 2.5vw, 24px) clamp(12px, 2.6vw, 32px) 32px !important;
    background: #f3f7fb !important;
    font-family: 'Segoe UI', Arial, sans-serif !important; color: #23364b !important;
    --body-background-fill: #f3f7fb; --body-text-color: #23364b;
    --background-fill-primary: #fff; --background-fill-secondary: #f5f8fc;
}
.gradio-container main.app {padding: 0 !important; width: 100% !important;}
.gradio-container main.app, .gradio-container main.app > .wrap, .gradio-container .contain {
    min-width: 0 !important; max-width: 100% !important;
}
.gradio-container .html-container {padding: 0 !important;}
.gradio-container .tabs, .gradio-container .tab-container {min-width: 0 !important; max-width: 100%;}
.gradio-container .prose {color: #52677d; font-size: 14px; line-height: 1.7;}
.gradio-container .prose h1, .gradio-container .prose h2,
.gradio-container .prose h3, .gradio-container .prose strong {color: #203b57;}
.gradio-container button, .gradio-container input, .gradio-container textarea {font-family: inherit;}
.gradio-container button:focus-visible {outline: 3px solid #a8caff !important; outline-offset: 3px;}
.gradio-container input[type=radio], .gradio-container input[type=range] {accent-color: #2469d5;}
.gradio-container code {color: #2e5c8b; border-radius: 5px;}

#medical-header {padding: 0 !important; margin-bottom: 4px;}
.medical-header {padding: 4px 0 20px;}
.brand-bar, .brand, .brand-meta, .hero-intro, .header-stats {display: flex; align-items: center;}
.brand-bar {justify-content: space-between; gap: 16px; margin-bottom: 25px;}
.brand {gap: 11px;}
.brand-icon {display: grid; place-items: center; width: 42px; height: 42px; border-radius: 13px;
    background: #2469d5; color: white; box-shadow: 0 5px 12px #2469d51a;}
.brand-icon svg {width: 25px; height: 25px;}
.brand-icon svg, .brand-icon svg path {color: #fff !important; stroke: #fff !important;}
.brand-name {color: #163b64; font-size: 21px; font-weight: 750; letter-spacing: -.5px;}
.brand-name span {color: #198b9b;}
.brand-caption {display: block; margin-top: 1px; color: #74869a; font-size: 10px; font-weight: 600; letter-spacing: 1.35px;}
.brand-meta {gap: 9px; flex-wrap: wrap; justify-content: flex-end;}
.local-badge, .research-badge {display: inline-flex; align-items: center; gap: 7px; padding: 7px 11px;
    font-size: 11px; font-weight: 600; border-radius: 7px; white-space: nowrap;}
.local-badge {background: #e8f5f3; color: #187a73;}
.local-badge::before {content: ''; width: 6px; height: 6px; border-radius: 50%; background: #25958a;}
.research-badge {background: #eaf1fc; color: #3f6d9b;}
.hero-intro {justify-content: space-between; gap: 24px;}
.eyebrow {margin: 0 0 7px; color: #1b8392; font-size: 10px; font-weight: 750; letter-spacing: 1.8px;}
.hero-copy h1 {margin: 0 0 7px; color: #173957; font-size: 31px; font-weight: 720; letter-spacing: -.8px; line-height: 1.25;}
.hero-copy p {margin: 0; color: #708297; font-size: 13px; line-height: 1.65;}
.header-stats {flex-shrink: 0; gap: 25px; padding-left: 25px; border-left: 1px solid #d9e5ef;}
.header-stat strong {display: block; color: #2868b6; font-size: 27px; font-weight: 700; line-height: 1.25;}
.header-stat span {color: #73859a; font-size: 11px;}

#active-model {background: #eaf2fc; border: 1px solid #dce8f8; border-radius: 10px; padding: 10px 14px !important;}
#active-model p {color: #506f90; font-size: 12px; line-height: 1.6; margin: 0;}
#active-model strong {color: #285b91; font-weight: 650;}
#model-panel {margin: 0 0 5px; border: 1px solid #dce6ef !important; border-radius: 11px !important;
    background: #fff !important; box-shadow: none !important;}
#model-panel > button {color: #526a83; font-size: 12px; padding: 12px 15px;}
#model-panel .model-controls {align-items: end; padding: 2px 2px 7px; gap: 12px;}
.model-controls button {min-height: 42px !important; border-radius: 9px !important; font-size: 12px;}

.gradio-container .tabs {border: none !important; background: transparent !important;}
.gradio-container [role=tablist] {background: #fff; border: 1px solid #dce6ef !important;
    border-radius: 12px; padding: 5px !important; gap: 4px; margin-bottom: 0; box-shadow: 0 2px 4px #213d5b03;}
.gradio-container [role=tab] {border: 0 !important; border-radius: 8px !important; margin: 0 !important;
    padding: 12px 21px !important; background: transparent !important; color: #677e94 !important;
    font-size: 13px !important; font-weight: 600; box-shadow: none !important;
    transition: background .15s, color .15s;}
.gradio-container [role=tab]:hover {background: #f5f9ff !important; color: #2469d5 !important;}
.gradio-container [role=tab][aria-selected=true] {background: #eaf2ff !important; color: #1d5ebd !important;}
.gradio-container [role=tabpanel] {border: 0 !important; padding: 22px 0 0 !important; background: transparent !important;}

.medical-card {background: #fff !important; border: 1px solid #dce6ef !important;
    border-radius: 16px !important; padding: 23px !important; box-shadow: 0 4px 16px #24456904;
    gap: 16px !important; min-width: 0;}
.medical-row {gap: 20px !important; align-items: stretch;}
.card-heading {display: flex; align-items: flex-start; gap: 11px; margin-bottom: 1px;}
.step-number {display: grid; place-items: center; width: 32px; height: 32px; flex-shrink: 0;
    border: 1px solid #dce9fb; border-radius: 10px; color: #3474ce; background: #eff5ff; font-size: 12px; font-weight: 700;}
.card-heading h2 {font-size: 16px; color: #203f5c; margin: 0 0 3px; font-weight: 650; line-height: 1.5;}
.card-heading p {font-size: 11px; color: #8393a4; margin: 0; line-height: 1.65;}
#image-upload {border: 1px dashed #b9cfe5 !important; border-radius: 12px !important; background: #f7faff !important;}
#image-upload .wrap {background: #f7faff !important;}
#image-upload svg {color: #6c9acb;}
.upload-hint {margin: -5px 0 0; color: #8595a6; font-size: 11px; line-height: 1.6;}
.medical-primary, .medical-secondary {min-height: 46px !important; border-radius: 10px !important;
    font-size: 13px !important; font-weight: 650 !important; box-shadow: none !important; transition: background .15s;}
.medical-primary:not(:disabled) {box-shadow: 0 4px 10px #2469d518 !important;}
.medical-primary:disabled, .medical-secondary:disabled {opacity: .5 !important;}
.analysis-actions {gap: 10px !important;}
#prediction-result {min-height: 164px; padding: 0 !important;}
#prediction-result .prose {font-size: 13px;}
#prediction-result h3 {margin: 7px 0 12px; font-size: 23px; line-height: 1.4; color: #214f7f; font-weight: 650;}
.result-placeholder {display: flex; flex-direction: column; justify-content: center; align-items: center;
    text-align: center; min-height: 185px; padding: 20px; background: #f8fbfe; border: 1px solid #e8eff6; border-radius: 12px;}
.result-placeholder .result-symbol {display: grid; place-items: center; margin-bottom: 13px;
    width: 46px; height: 46px; border: 7px solid #eef4fc; border-radius: 50%; color: #83a6cd;
    box-shadow: 0 0 0 1px #d7e5f6; font-size: 25px; line-height: 1;}
#prediction-result .result-placeholder h3 {margin: 0 0 6px; color: #536f8b; font-size: 14px; font-weight: 600;}
.result-placeholder p {font-size: 11px; color: #8799aa; margin: 0; max-width: 290px; line-height: 1.75;}
#class-scores {border: none !important; padding: 0 !important;}
.gradio-container table {font-size: 12px !important; color: #34495e;}
.gradio-container th, .gradio-container td {border-color: #e1e9f1 !important;}
.gradio-container thead, .gradio-container th, .gradio-container th button {background: #f3f7fc !important; color: #536d87 !important;}
.gradio-container td {background: inherit;}
.gradio-container td button {color: #34495e;}

.section-intro {padding: 0 0 5px;}
.section-intro .eyebrow {margin-bottom: 5px;}
.section-intro h2 {font-size: 23px; color: #224560; font-weight: 650; margin: 0 0 7px; letter-spacing: -.4px;}
.section-intro p {color: #75899c; font-size: 12px; line-height: 1.8; margin: 0; max-width: 840px;}
.medical-accordion {background: #fff !important; border: 1px solid #dce6ef !important;
    border-radius: 11px !important; box-shadow: none !important;}
.medical-accordion > button {font-size: 12px; color: #516b86; padding: 14px 16px;}
.medical-card .block {box-shadow: none !important;}
.medical-card .form {background: transparent !important; border: 0 !important;}
.medical-card .file-preview, .medical-card [data-testid=file] {background: #f8fbff; border-color: #dce6ef;}
.medical-card .outlined-upload {
    border: 1px dashed #b9cfe5 !important; border-radius: 12px !important;
    padding: 12px 14px !important; background: #f7faff !important;
}
.medical-card .outlined-upload .wrap {background: #f7faff !important;}
.medical-card .outlined-upload button {background: transparent !important;}
.medical-card .outlined-upload svg {color: #6c9acb;}
.medical-card .outlined-upload:hover {border-color: #8cb0d9 !important;}
.medical-card .outlined-upload:focus-within {outline: 2px solid #a8caff; outline-offset: 3px;}
#training-status {background: #eef6ff; border: 1px solid #dceafb; border-radius: 10px; padding: 12px 14px !important;}
#training-status p {font-size: 12px; color: #476d91;}
#training-progress {border: none !important; padding: 0 !important;}
.medical-footnote {display: flex; gap: 9px; padding: 14px 17px; color: #70879c; background: #edf4fa;
    border: 1px solid #dfeaf4; border-radius: 10px; font-size: 11px; line-height: 1.8;}
.medical-footnote strong {color: #4d6f8e; font-weight: 600; white-space: nowrap;}
.workflow-grid, .class-grid {display: grid; grid-template-columns: repeat(4, 1fr); gap: 13px;}
.workflow-step {background: #fff; border: 1px solid #dce6ef; border-radius: 12px; padding: 18px;}
.workflow-step span {color: #278b98; font-size: 11px; font-weight: 700;}
.workflow-step h3 {color: #2d4d6b; font-size: 14px; margin: 10px 0 5px; font-weight: 650;}
.workflow-step p {color: #8293a4; font-size: 11px; line-height: 1.8; margin: 0;}
.class-grid {grid-template-columns: repeat(3, 1fr);}
.class-item {display: flex; align-items: flex-start; gap: 12px; border: 1px solid #e0e9f1; background: #fff; border-radius: 11px; padding: 16px;}
.class-code {color: #3276a6; background: #eef6fc; border-radius: 7px; min-width: 50px; text-align: center;
    padding: 6px 8px; font-size: 10px; font-weight: 700; letter-spacing: .5px;}
.class-item h3 {color: #526e87; font-size: 12px; line-height: 1.7; margin: 3px 0; font-weight: 500;}
.subheading {font-size: 16px; color: #30516d; margin: 9px 0 14px; font-weight: 650;}
.app-footer {display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; padding: 20px 2px 0;
    color: #8a9bad; font-size: 10px; border-top: 1px solid #e0e8f1; margin-top: 8px;}
.app-footer strong {color: #68819a; font-weight: 650;}
.gradio-container footer:not(.app-footer) {display: none !important;}

@media (max-width: 860px) {
    .gradio-container {padding: 18px 20px 24px !important;}
    .brand-caption {font-size: 9px; letter-spacing: .9px;}
    .hero-copy h1 {font-size: 26px;}
    .header-stats {gap: 16px; padding-left: 16px;}
    .medical-card {padding: 19px !important;}
    .class-grid, .workflow-grid {grid-template-columns: repeat(2, 1fr);}
}
@media (max-width: 600px) {
    .gradio-container {padding: 14px 12px 20px !important;}
    .brand-bar {gap: 10px; margin-bottom: 21px;}
    .brand-name {font-size: 19px;}
    .brand-caption {font-size: 8px; letter-spacing: .5px;}
    .brand-icon {width: 36px; height: 36px; border-radius: 11px;}
    .research-badge {display: none;}
    .local-badge {font-size: 9px; padding: 7px 8px;}
    .hero-intro {align-items: flex-start; flex-direction: column; gap: 17px;}
    .hero-copy h1 {font-size: 26px;}
    .hero-copy p {font-size: 12px;}
    .header-stats {border-left: 0; padding-left: 0; gap: 26px;}
    .header-stat {display: flex; align-items: center; gap: 8px;}
    .header-stat strong {font-size: 23px;}
    .header-stat span {font-size: 10px;}
    .gradio-container [role=tablist] {overflow-x: auto; flex-wrap: nowrap !important;}
    .gradio-container [role=tab] {white-space: nowrap; padding: 11px 12px !important; font-size: 11px !important;}
    .gradio-container [role=tabpanel] {padding-top: 15px !important;}
    .medical-card {padding: 17px !important; border-radius: 13px !important;}
    .medical-footnote {flex-direction: column; gap: 3px;}
    .class-grid {grid-template-columns: 1fr;}
    .workflow-step {padding: 14px;}
    .section-intro h2 {font-size: 21px;}
}
"""
