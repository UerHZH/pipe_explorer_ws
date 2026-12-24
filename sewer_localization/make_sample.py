#!/usr/bin/env python3
"""在你自己的电脑上运行：列出视频信息，并抽一小部分画面打包（不用上传整段视频）。
用法: pip install opencv-python-headless numpy
      python3 make_sample.py 视频文件夹
生成 sample.zip（通常几 MB），发给我即可。
"""
import io
import os
import sys
import zipfile

import cv2

VIDEO = ('.mp4', '.avi', '.mov', '.mkv', '.mpg', '.mpeg', '.wmv', '.m4v')


def main(root, per_video=40, burst=10, width=640):
    report = []
    with zipfile.ZipFile('sample.zip', 'w') as z:
        for folder, _, files in os.walk(root):
            for fn in sorted(files):
                path = os.path.join(folder, fn)
                rel = os.path.relpath(path, root)
                size = os.path.getsize(path) / 1e6
                if not fn.lower().endswith(VIDEO):
                    report.append(f'{rel}\t{size:.1f} MB')
                    continue
                cap = cv2.VideoCapture(path)
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                w, h = int(cap.get(3)), int(cap.get(4))
                report.append(f'{rel}\t{size:.1f} MB\t{w}x{h}\t{cap.get(cv2.CAP_PROP_FPS):.2f} fps\t{n} 帧')
                # 均匀抽 per_video 张 + 中段连续 burst 张（看运动快慢）
                wanted = {int(i * max(n - 1, 0) / per_video) for i in range(per_video)}
                wanted |= set(range(n // 2, min(n, n // 2 + burst)))
                for i in sorted(wanted):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    ok, img = cap.read()
                    if not ok:
                        continue
                    if img.shape[1] > width:
                        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])))
                    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    z.writestr(f'{os.path.splitext(rel)[0]}/frame_{i:06d}.jpg', buf.tobytes())
                cap.release()
        z.writestr('files.txt', '\n'.join(report))
    print('\n'.join(report))
    print(f'\n已生成 sample.zip，大小 {os.path.getsize("sample.zip") / 1e6:.1f} MB')


if __name__ == '__main__':
    main(sys.argv[1])
