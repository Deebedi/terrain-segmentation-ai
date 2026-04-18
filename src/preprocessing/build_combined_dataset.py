import os
import shutil

BASE = "data"
OUT_IMG = os.path.join(BASE, "combined", "images")
OUT_LBL = os.path.join(BASE, "combined", "labels")

os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_LBL, exist_ok=True)


def copy_pair(img_path, lbl_path, prefix):
    for file in os.listdir(img_path):
        if file.endswith(".png"):
            img_file = os.path.join(img_path, file)
            lbl_file = os.path.join(lbl_path, file)

            if os.path.exists(lbl_file):
                new_name = f"{prefix}_{file}"
                shutil.copy(img_file, os.path.join(OUT_IMG, new_name))
                shutil.copy(lbl_file, os.path.join(OUT_LBL, new_name))
            else:
                print(f"Missing label for {file} in {prefix}")


# -------- RELLIS --------
rellis_img_base = os.path.join(
    BASE, "Rellis", "Rellis_3D_pylon_camera_node", "Rellis-3D")
rellis_lbl_base = os.path.join(
    BASE, "Rellis", "Rellis_3D_pylon_camera_node_label_id", "Rellis-3D")

if os.path.exists(rellis_img_base) and os.path.exists(rellis_lbl_base):
    for seq in os.listdir(rellis_img_base):
        img_dir = os.path.join(rellis_img_base, seq, "pylon_camera_node")
        lbl_dir = os.path.join(rellis_lbl_base, seq,
                               "pylon_camera_node_label_id")

        if os.path.exists(img_dir) and os.path.exists(lbl_dir):
            copy_pair(img_dir, lbl_dir, f"rellis_{seq}")
    print("Finished RELLIS merge")
else:
    print("Warning: RELLIS dataset not found, skipping...")


# -------- GREAT OUTDOORS --------
go_img = os.path.join(BASE, "The great outdoor",
                      "pylon_camera_node", "pylon_camera_node", "00000")
go_lbl = os.path.join(BASE, "The great outdoor",
                      "pylon_camera_node_label_id", "pylon_camera_node_label_id", "00000")

if os.path.exists(go_img) and os.path.exists(go_lbl):
    copy_pair(go_img, go_lbl, "go_00000")
    print("Finished Great Outdoors merge")
else:
    print("Warning: Great Outdoors dataset not found, skipping...")


# -------- RUGD --------
rugd_base = os.path.join(
    BASE, "RugD", "RUGD_frames-with-annotations", "RUGD_frames-with-annotations")

if os.path.exists(rugd_base):
    for scene in os.listdir(rugd_base):
        scene_path = os.path.join(rugd_base, scene)

        if os.path.isdir(scene_path):
            copy_pair(scene_path, scene_path, f"rugd_{scene}")
    print("Finished RUGD merge")
else:
    print("Warning: RUGD dataset not found, skipping...")


print("DONE ✅")
