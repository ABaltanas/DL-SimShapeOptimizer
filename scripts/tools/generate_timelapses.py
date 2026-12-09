import argparse
import concurrent.futures
import glob
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

from aerodynamic_optimizer.paths import PROJECT_ROOT, STUDIES_DIR

BASE_DIR = str(STUDIES_DIR)

def get_clean_pngs(case_dir):
    pngs = []
    for f in os.listdir(case_dir):
        if not f.lower().endswith('.png'):
            continue
        if 'zone' in f.lower():
            continue
        if f.startswith('._'):
            continue
        pngs.append(f)
    return pngs

def sort_key(filename):
    m = re.match(r'epochs(\d+)_candidate(\w+)\.png', filename)
    if m:
        epoch = int(m.group(1))
        cand_str = m.group(2)
        if cand_str.isdigit():
            cand_val = int(cand_str)
        else:
            cand_val = 999999
        return (epoch, cand_val)
    return (999999, 999999)

def case_sort_key(name):
    m = re.match(r'case_(\d+)', name)
    if m:
        return int(m.group(1))
    return 999999

def generate_case_media(case_dir, study_rel_path, case_name):
    print(f"Starting {study_rel_path} / {case_name}...")
    pngs = get_clean_pngs(case_dir)
    if not pngs:
        print(f"No PNGs found in {case_dir}")
        return None
    
    pngs_sorted = sorted(pngs, key=sort_key)
    
    # Paths for output files
    case_mp4_local = os.path.join(case_dir, f"{case_name}.mp4")
    case_gif_local = os.path.join(case_dir, f"{case_name}.gif")
    
    parent_dir = os.path.dirname(case_dir)
    case_mp4_parent = os.path.join(parent_dir, f"{case_name}.mp4")
    case_gif_parent = os.path.join(parent_dir, f"{case_name}.gif")

    # Skip if already exists
    all_v_dir = os.path.join(str(PROJECT_ROOT / "tmp" / "all_videos"), study_rel_path)
    case_mp4_all = os.path.join(all_v_dir, f"{case_name}.mp4")
    case_gif_all = os.path.join(all_v_dir, f"{case_name}.gif")
    if (os.path.exists(case_mp4_local) and os.path.exists(case_gif_local) and
        os.path.exists(case_mp4_parent) and os.path.exists(case_gif_parent) and
        os.path.exists(case_mp4_all) and os.path.exists(case_gif_all)):
        print(f"Skipping case media generation for {study_rel_path} / {case_name} (already exists)")
        return case_mp4_local
    
    # 1. Generate video using ffmpeg
    cmd_video = [
        'ffmpeg', '-y',
        '-f', 'image2pipe',
        '-framerate', '20',
        '-i', '-',
        '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
        '-c:v', 'libopenh264',
        '-pix_fmt', 'yuv420p',
        case_mp4_local
    ]
    
    p = subprocess.Popen(cmd_video, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for img in pngs_sorted:
            img_path = os.path.join(case_dir, img)
            with open(img_path, 'rb') as f:
                p.stdin.write(f.read())
        p.stdin.close()
        p.wait()
    except Exception as e:
        print(f"Error writing to ffmpeg pipe for {case_name}: {e}")
        try:
            p.kill()
        except:
            pass
        return None
        
    if p.returncode != 0:
        err = p.stderr.read().decode()
        print(f"ffmpeg error for {case_name}: {err}")
        return None
        
    # 2. Generate GIF using ffmpeg from the generated video
    cmd_gif = [
        'ffmpeg', '-y',
        '-i', case_mp4_local,
        '-vf', 'fps=10,scale=640:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse',
        case_gif_local
    ]
    subprocess.run(cmd_gif, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    # 3. Copy to parent directory
    try:
        shutil.copy2(case_mp4_local, case_mp4_parent)
        shutil.copy2(case_gif_local, case_gif_parent)
    except Exception as e:
        print(f"Error copying local files for {case_name} to parent: {e}")
    
    # 4. Copy to all_videos/study_rel_path/
    all_v_dir = os.path.join(str(PROJECT_ROOT / "tmp" / "all_videos"), study_rel_path)
    os.makedirs(all_v_dir, exist_ok=True)
    try:
        shutil.copy2(case_mp4_local, os.path.join(all_v_dir, f"{case_name}.mp4"))
        shutil.copy2(case_gif_local, os.path.join(all_v_dir, f"{case_name}.gif"))
    except Exception as e:
        print(f"Error copying to all_videos for {case_name}: {e}")
    
    print(f"Finished {study_rel_path} / {case_name}")
    return case_mp4_local

def generate_grid_video(geometry_dir, study_rel_path, case_videos):
    # case_videos is a list of tuples (case_name, case_video_path)
    N = len(case_videos)
    if N <= 1:
        return
    
    print(f"Generating grid video for {study_rel_path} with {N} cases...")
    
    # Layout calculation (preferring vertical/square stacking for wide inputs)
    if N == 2:
        cols, rows = 1, 2
    elif N == 3:
        cols, rows = 2, 2
    elif N == 4:
        cols, rows = 2, 2
    elif N <= 6:
        cols, rows = 2, 3
    elif N <= 9:
        cols, rows = 3, 3
    elif N <= 12:
        cols, rows = 3, 4
    else:
        cols = int(math.ceil(math.sqrt(N)))
        rows = int(math.ceil(N / cols))
        if cols > rows:
            cols, rows = rows, cols
        
    # Scale width for each input video (total width ~1920)
    W = 1920 // cols
    H = int(W * 437 / 1770)
    # Make divisible by 2
    W = (W // 2) * 2
    H = (H // 2) * 2
    
    # Construct ffmpeg command
    cmd = ['ffmpeg', '-y']
    for _, v_path in case_videos:
        cmd.extend(['-i', v_path])
        
    # Build filter complex
    filters = []
    for i in range(N):
        filters.append(f"[{i}:v]scale={W}:{H}[v{i}]")
        
    layout_parts = []
    for i in range(N):
        col = i % cols
        row = i // cols
        layout_parts.append(f"{col * W}_{row * H}")
        
    layout_str = "|".join(layout_parts)
    stack_inputs = "".join(f"[v{i}]" for i in range(N))
    filters.append(f"{stack_inputs}xstack=inputs={N}:layout={layout_str}[outv]")
    
    cmd.extend(['-filter_complex', "; ".join(filters)])
    cmd.extend(['-map', '[outv]'])
    cmd.extend(['-c:v', 'libopenh264', '-pix_fmt', 'yuv420p'])
    
    grid_mp4_local = os.path.join(geometry_dir, "grid_cases.mp4")
    cmd.append(grid_mp4_local)
    
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if res.returncode != 0:
        print(f"Error generating grid video for {study_rel_path}: {res.stderr.decode()}")
        return
        
    # Copy to all_videos/study_rel_path/
    all_v_dir = os.path.join(str(PROJECT_ROOT / "tmp" / "all_videos"), study_rel_path)
    os.makedirs(all_v_dir, exist_ok=True)
    try:
        shutil.copy2(grid_mp4_local, os.path.join(all_v_dir, "grid_cases.mp4"))
        
        # Also copy to extra names for safety
        shutil.copy2(grid_mp4_local, os.path.join(geometry_dir, "cases_grid.mp4"))
        shutil.copy2(grid_mp4_local, os.path.join(all_v_dir, "cases_grid.mp4"))
    except Exception as e:
        print(f"Error copying grid video files for {study_rel_path}: {e}")
    
    print(f"Finished grid video for {study_rel_path}")

def main():
    parser = argparse.ArgumentParser(
        description="Generate MP4/GIF timelapses and grid videos from study plots."
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=BASE_DIR,
        help="Root directory containing study folders (default: studies/).",
    )
    args = parser.parse_args()

    base = args.base_dir
    all_geom_dirs = glob.glob(os.path.join(base, '**/plots/geometry'), recursive=True) + \
                     glob.glob(os.path.join(base, '**/plots/geometries'), recursive=True)
    
    geom_dirs = []
    for d in all_geom_dirs:
        if 'old_not_important' in d:
            continue
        geom_dirs.append(d)
    
    print(f"Found {len(geom_dirs)} geometry directories to process.")
    
    case_tasks = []
    for g_dir in geom_dirs:
        # Get study relative path grandparent of plots/geometry
        study_dir = os.path.dirname(os.path.dirname(g_dir))
        study_rel_path = os.path.relpath(study_dir, base)
        
        # Find directories inside starting with case_
        cases = [d for d in os.listdir(g_dir) if os.path.isdir(os.path.join(g_dir, d)) and d.startswith('case_')]
        cases_sorted = sorted(cases, key=case_sort_key)
        
        for c in cases_sorted:
            case_dir = os.path.join(g_dir, c)
            case_tasks.append((case_dir, study_rel_path, c, g_dir))
            
    print(f"Found {len(case_tasks)} case studies in total.")
    
    # Run case media generation in parallel (max 6 workers)
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        future_to_task = {
            executor.submit(generate_case_media, task[0], task[1], task[2]): task
            for task in case_tasks
        }
        for future in concurrent.futures.as_completed(future_to_task):
            task = future_to_task[future]
            case_dir, study_rel_path, case_name, g_dir = task
            try:
                mp4_path = future.result()
                if mp4_path:
                    if g_dir not in results:
                        results[g_dir] = []
                    results[g_dir].append((case_name, mp4_path, study_rel_path))
            except Exception as e:
                print(f"Task {study_rel_path}/{case_name} failed: {e}")
                
    # Now generate grid videos for each geometry directory
    for g_dir, case_videos in results.items():
        case_videos_sorted = sorted(case_videos, key=lambda x: case_sort_key(x[0]))
        study_rel_path = case_videos_sorted[0][2]
        generate_grid_video(g_dir, study_rel_path, [(name, path) for name, path, _ in case_videos_sorted])

if __name__ == '__main__':
    main()
