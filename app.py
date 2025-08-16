import streamlit as st
import cv2
import numpy as np
import tempfile
import math

# ==================================
# 도트 애니메이션 프레임 생성 함수
# ==================================
def create_dot_frame(frame, grid_size, mode):
    h, w, _ = frame.shape
    dot_canvas = np.zeros_like(frame)
    min_radius = 2
    max_radius = grid_size // 2

    if mode.startswith('하프톤'):
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for y in range(0, h, grid_size):
            for x in range(0, w, grid_size):
                roi = gray_frame[y:y + grid_size, x:x + grid_size]
                if roi.size == 0: continue
                brightness = np.mean(roi)
                radius = int((brightness / 255) * max_radius)
                center_x, center_y = x + grid_size // 2, y + grid_size // 2
                cv2.circle(dot_canvas, (center_x, center_y), radius, (255, 255, 255), -1)

    elif mode.startswith('점묘법'):
        for y in range(0, h, grid_size):
            for x in range(0, w, grid_size):
                roi = frame[y:y + grid_size, x:x + grid_size]
                if roi.size == 0: continue
                avg_color_bgr = np.mean(roi, axis=(0, 1))
                
                radius = max_radius

                if "[밝기]" in mode:
                    gray_val = 0.299 * avg_color_bgr[2] + 0.587 * avg_color_bgr[1] + 0.114 * avg_color_bgr[0]
                    radius = int(min_radius + (gray_val / 255) * (max_radius - min_radius))
                
                elif "[채도]" in mode:
                    hsv_color = cv2.cvtColor(np.uint8([[avg_color_bgr]]), cv2.COLOR_BGR2HSV)[0][0]
                    saturation = hsv_color[1]
                    radius = int(min_radius + (saturation / 255) * (max_radius - min_radius))

                center_x, center_y = x + grid_size // 2, y + grid_size // 2
                cv2.circle(dot_canvas, (center_x, center_y), radius, tuple(int(c) for c in avg_color_bgr), -1)
                
    return dot_canvas

# ==========================
# 패턴 마스크 생성 함수
# ==========================
def create_pattern_mask(shape, pattern, size, angle, speed, frame_count):
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    offset = int(frame_count * speed)
    cx, cy = w // 2, h // 2

    def rotate_coords(x, y, angle_rad):
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        nx = cos_a * (x - cx) - sin_a * (y - cy) + cx
        ny = sin_a * (x - cx) + cos_a * (y - cy) + cy
        return int(nx), int(ny)

    angle_rad = math.radians(angle)
    
    # ✨ (변경점 1) 패턴 이름을 한글로 변경
    if pattern == "세로 줄무늬":
        for x_base in range(-w, w * 2, size * 2):
            x = (x_base + offset)
            x1_rot, y1_rot = rotate_coords(x, 0, angle_rad)
            x2_rot, y2_rot = rotate_coords(x, h, angle_rad)
            x3_rot, y3_rot = rotate_coords(x + size, h, angle_rad)
            x4_rot, y4_rot = rotate_coords(x + size, 0, angle_rad)
            pts = np.array([[x1_rot, y1_rot], [x2_rot, y2_rot], [x3_rot, y3_rot], [x4_rot, y4_rot]], np.int32)
            cv2.fillConvexPoly(mask, pts, 255)

    elif pattern == "가로 줄무늬":
        for y_base in range(-h, h * 2, size * 2):
            y = (y_base + offset)
            x1_rot, y1_rot = rotate_coords(0, y, angle_rad)
            x2_rot, y2_rot = rotate_coords(w, y, angle_rad)
            x3_rot, y3_rot = rotate_coords(w, y + size, angle_rad)
            x4_rot, y4_rot = rotate_coords(0, y + size, angle_rad)
            pts = np.array([[x1_rot, y1_rot], [x2_rot, y2_rot], [x3_rot, y3_rot], [x4_rot, y4_rot]], np.int32)
            cv2.fillConvexPoly(mask, pts, 255)
    
    elif pattern == "체커보드":
         for y in range(0, h, size):
            for x in range(0, w, size):
                if ((x // size + y // size) % 2) == 0:
                    mask[y:y + size, x:x + size] = 255
         if offset != 0:
            mask = np.roll(mask, shift=offset, axis=0)
            mask = np.roll(mask, shift=offset, axis=1)
            
    elif pattern == "도트":
        for y in range(0, h + size, size * 2):
            for x in range(0, w + size, size * 2):
                cv2.circle(mask, ((x + offset) % (w + size), y), size // 2, 255, -1)

    elif pattern == "노이즈":
        np.random.seed(frame_count)
        mask = np.random.choice([0, 255], size=(h, w), p=[0.5, 0.5]).astype(np.uint8)

    # ... 다른 패턴들도 한글 이름으로 변경 ...

    return mask
    
# ==========================
# Streamlit UI
# ==========================
st.set_page_config(page_title="통합 영상 효과 스튜디오", layout="wide")
st.title("🎬 통합 영상 효과 스튜디오")
st.write("패턴 합성 또는 도트 애니메이션 효과를 적용하여 새로운 영상을 만드세요!")

with st.sidebar:
    st.header("⚙️ 설정")
    video1 = st.file_uploader("영상 1 업로드", type=["mp4", "avi", "mov"], key="vid1")
    video2 = st.file_uploader("영상 2 업로드 (선택)", type=["mp4", "avi", "mov"], key="vid2")

    # ✨ (변경점 2) UI 메뉴를 한글로 변경
    pattern_options = [
        "세로 줄무늬", "가로 줄무늬", "체커보드", "도트", "노이즈",
        "하프톤 (영상 1 기준)", 
        "점묘법 [고정 크기] (영상 1 기준)", "점묘법 [밝기] (영상 1 기준)", "점묘법 [채도] (영상 1 기준)",
        "하프톤 (영상 2 기준)", 
        "점묘법 [고정 크기] (영상 2 기준)", "점묘법 [밝기] (영상 2 기준)", "점묘법 [채도] (영상 2 기준)"
    ]
    pattern_type = st.selectbox("효과 종류 선택", pattern_options)

    is_dot_mode = "하프톤" in pattern_type or "점묘법" in pattern_type
    
    if is_dot_mode:
        grid_size = st.slider("도트 크기 (값이 클수록 세밀해짐)", 10, 100, 20, 5)
    else:
        pattern_size = st.slider("패턴 크기", 5, 200, 50)
        pattern_angle = st.slider("패턴 각도", 0, 180, 0)
        pattern_speed = st.slider("패턴 이동 속도", -10.0, 10.0, 1.0, 0.1)
    
    st.header("🎬 처리")
    run_preview = st.button("미리보기 (3초)")
    run_full = st.button("전체 영상 합성 & 다운로드", type="primary")

# --- 메인 화면 처리 로직 ---
if run_preview or run_full:
    if "영상 1" in pattern_type and not video1:
        st.error("해당 효과를 사용하려면 '영상 1'을 업로드해야 합니다.")
    elif "영상 2" in pattern_type and not video2:
        st.error("해당 효과를 사용하려면 '영상 2'를 업로드해야 합니다.")
    elif video1 or not is_dot_mode:
        is_preview = run_preview and not run_full
        cap1, cap2 = None, None
        
        if video1:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tfile1:
                tfile1.write(video1.read())
                cap1 = cv2.VideoCapture(tfile1.name)
        if video2:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tfile2:
                tfile2.write(video2.read())
                cap2 = cv2.VideoCapture(tfile2.name)

        base_cap = cap1 if cap1 else cap2
        fps = base_cap.get(cv2.CAP_PROP_FPS)
        if fps == 0: fps = 30.0
        w = int(base_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(base_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(base_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        black_frame = np.zeros((h, w, 3), dtype=np.uint8)

        if is_preview:
            total_frames = min(total_frames, int(fps * 3))
            st.info("3초 미리보기를 생성중입니다...")
        else:
            st.info("전체 영상을 합성중입니다...")
        
        out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
        progress_bar = st.progress(0, text="합성 중...")
        
        for frame_count in range(total_frames):
            ret1, frame1 = (cap1.read() if cap1 else (True, black_frame))
            ret2, frame2 = (cap2.read() if cap2 else (True, black_frame))
            
            if not ret1 and not ret2: break
            if not ret1: frame1 = black_frame
            if not ret2: frame2 = black_frame
            
            if is_dot_mode:
                target_frame = frame1 if "영상 1" in pattern_type else frame2
                merged = create_dot_frame(target_frame, grid_size, pattern_type)
            else:
                mask_bin = create_pattern_mask(frame1.shape, pattern_type, pattern_size,
                                              pattern_angle, pattern_speed, frame_count)
                mask_inv = cv2.bitwise_not(mask_bin)
                part1 = cv2.bitwise_and(frame1, frame1, mask=mask_bin)
                part2 = cv2.bitwise_and(frame2, frame2, mask=mask_inv)
                merged = cv2.add(part1, part2)

            out.write(merged)
            progress_bar.progress((frame_count + 1) / total_frames, text=f"프레임 {frame_count+1}/{total_frames} 처리 중")

        if cap1: cap1.release()
        if cap2: cap2.release()
        out.release()
        progress_bar.empty()
        st.success("합성 완료!")

        if is_preview:
            st.video(out_path)
        else:
            with open(out_path, "rb") as f:
                st.download_button("📥 합성된 영상 다운로드", f, file_name="effect_video.mp4")
    else:
        st.error("합성할 영상을 하나 이상 업로드해주세요.")
else:
    st.info("사이드바에서 영상을 업로드하고 효과를 선택한 후 버튼을 눌러주세요.")