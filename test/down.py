import os
import time
import requests
from pathlib import Path
import urllib.parse
from tqdm import tqdm
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

def download_zip_file(url, destination_folder):
    """
    Tải file zip từ URL và lưu vào folder đích
    
    Args:
        url (str): URL của file zip cần tải
        destination_folder (str): Đường dẫn folder đích
    """
    file_path = None
    try:
        # Tạo folder đích nếu chưa tồn tại
        Path(destination_folder).mkdir(parents=True, exist_ok=True)
        
        # Lấy tên file từ URL
        parsed_url = urllib.parse.urlparse(url)
        filename = os.path.basename(parsed_url.path)
        
        # Đường dẫn đầy đủ của file đích
        file_path = os.path.join(destination_folder, filename)
        
        print(f"Đang tải file từ: {url}")
        print(f"Lưu vào: {file_path}")
        
        # Tải file với tqdm progress bar
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        # Tạo progress bar với tqdm
        with open(file_path, 'wb') as file:
            with tqdm(
                total=total_size,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
                desc=filename,
                ncols=80
            ) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        file.write(chunk)
                        pbar.update(len(chunk))
        
        # Kiểm tra file đã tải có đúng kích thước không
        if total_size > 0:
            actual_size = os.path.getsize(file_path)
            if actual_size != total_size:
                raise Exception(f"File bị lỗi: kích thước thực tế {actual_size} != kích thước mong đợi {total_size}")
        
        print(f"\nTải hoàn thành! File đã được lưu tại: {file_path}")
        return file_path
        
    except requests.exceptions.RequestException as e:
        print(f"Lỗi khi tải file: {e}")
        # Xóa file thất bại
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
                print(f"🗑️ Đã xóa file thất bại: {file_path}")
            except Exception as del_error:
                print(f"⚠️ Không thể xóa file thất bại: {del_error}")
        return None
    except Exception as e:
        print(f"Lỗi: {e}")
        # Xóa file thất bại
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
                print(f"🗑️ Đã xóa file thất bại: {file_path}")
            except Exception as del_error:
                print(f"⚠️ Không thể xóa file thất bại: {del_error}")
        return None

def clean_incomplete_files(destination_folder, min_size_mb=1):
    """
    Xóa các file có kích thước quá nhỏ (có thể bị lỗi)
    
    Args:
        destination_folder (str): Đường dẫn folder cần kiểm tra
        min_size_mb (float): Kích thước tối thiểu (MB), file nhỏ hơn sẽ bị xóa
    """
    if not os.path.exists(destination_folder):
        return
    
    print(f"\n🔍 Kiểm tra file không hoàn chỉnh trong {destination_folder}...")
    
    min_size_bytes = min_size_mb * 1024 * 1024
    deleted_count = 0
    
    for filename in os.listdir(destination_folder):
        if filename.endswith('.zip'):
            file_path = os.path.join(destination_folder, filename)
            file_size = os.path.getsize(file_path)
            
            if file_size < min_size_bytes:
                try:
                    os.remove(file_path)
                    print(f"🗑️ Đã xóa file nhỏ: {filename} ({file_size/1024:.1f} KB)")
                    deleted_count += 1
                except Exception as e:
                    print(f"⚠️ Không thể xóa {filename}: {e}")
    
    if deleted_count > 0:
        print(f"✅ Đã xóa {deleted_count} file không hoàn chỉnh")
    else:
        print("✅ Không có file không hoàn chỉnh")

def download_multiple_files(urls, destination_folder):
    """
    Tải nhiều file từ danh sách URLs (tuần tự)
    
    Args:
        urls (list): Danh sách URLs cần tải
        destination_folder (str): Đường dẫn folder đích
    """
    print(f"Bắt đầu tải {len(urls)} file(s) tuần tự...")
    
    for i, url in enumerate(urls, 1):
        print(f"\n=== File {i}/{len(urls)} ===")
        start = time.time()
        result = download_zip_file(url, destination_folder)
        if result:
            print(f"✅ Tải thành công: {os.path.basename(result)}")
        else:
            print(f"❌ Tải thất bại: {url}")
        end = time.time()
        print(f"⏱️ Thời gian tải: {end - start:.2f} giây")
    
    print(f"\n🎉 Hoàn thành tải {len(urls)} file(s)!")
    
    # Dọn dẹp file không hoàn chỉnh
    clean_incomplete_files(destination_folder)

def download_multiple_files_parallel(urls, destination_folder, max_workers=3):
    """
    Tải nhiều file song song để tăng tốc
    
    Args:
        urls (list): Danh sách URLs cần tải
        destination_folder (str): Đường dẫn folder đích
        max_workers (int): Số luồng tải song song tối đa
    """
    print(f"Bắt đầu tải {len(urls)} file(s) song song với {max_workers} luồng...")
    
    def download_single(url):
        return download_zip_file(url, destination_folder)
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit tất cả tasks
        future_to_url = {executor.submit(download_single, url): url for url in urls}
        
        # Theo dõi kết quả
        completed = 0
        for future in as_completed(future_to_url):
            url = future_to_url[future]
            completed += 1
            try:
                result = future.result()
                if result:
                    print(f"✅ ({completed}/{len(urls)}) Tải thành công: {os.path.basename(result)}")
                else:
                    print(f"❌ ({completed}/{len(urls)}) Tải thất bại: {url}")
            except Exception as e:
                print(f"❌ ({completed}/{len(urls)}) Lỗi khi tải {url}: {e}")
    
    print(f"\n🎉 Hoàn thành tải {len(urls)} file(s)!")
    
    # Dọn dẹp file không hoàn chỉnh
    clean_incomplete_files(destination_folder)

if __name__ == "__main__":
    # Danh sách URLs cần tải
    urls_to_download = [
        # Thêm các URL khác vào đây
        
                # "https://aic-data.ledo.io.vn/Videos_K01.zip"
                # "https://aic-data.ledo.io.vn/Videos_K02.zip",
                # "https://aic-data.ledo.io.vn/Videos_K03.zip",
                # "https://aic-data.ledo.io.vn/Videos_K04.zip",
                # "https://aic-data.ledo.io.vn/Videos_K05.zip",

                # "https://aic-data.ledo.io.vn/Videos_K06.zip",
                # "https://aic-data.ledo.io.vn/Videos_K07.zip",
                # "https://aic-data.ledo.io.vn/Videos_K08.zip",
                # "https://aic-data.ledo.io.vn/Videos_K09.zip",
                # "https://aic-data.ledo.io.vn/Videos_K10.zip",
                # "https://aic-data.ledo.io.vn/Videos_K11.zip",
                # "https://aic-data.ledo.io.vn/Videos_K12.zip",

                # "https://aic-data.ledo.io.vn/Videos_K13.zip",
                # "https://aic-data.ledo.io.vn/Videos_K14.zip",
                # "https://aic-data.ledo.io.vn/Videos_K15.zip",
                # "https://aic-data.ledo.io.vn/Videos_K16.zip",
                # "https://aic-data.ledo.io.vn/Videos_K17.zip",
                # "https://aic-data.ledo.io.vn/Videos_K18.zip",
                "https://aic-data.ledo.io.vn/Videos_K19.zip",

                # "https://aic-data.ledo.io.vn/Videos_K20.zip",
                # "https://aic-data.ledo.io.vn/Videos_L21_a.zip",
                # "https://aic-data.ledo.io.vn/Videos_L22_a.zip",
                # "https://aic-data.ledo.io.vn/Videos_L23_a.zip",
                # "https://aic-data.ledo.io.vn/Videos_L24_a.zip",
                # "https://aic-data.ledo.io.vn/Videos_L25_a.zip",
                # "https://aic-data.ledo.io.vn/Videos_L26_a.zip",

                # "https://aic-data.ledo.io.vn/Videos_L26_b.zip",
                # "https://aic-data.ledo.io.vn/Videos_L26_c.zip",
                # "https://aic-data.ledo.io.vn/Videos_L26_d.zip",
                # "https://aic-data.ledo.io.vn/Videos_L26_e.zip",
                # "https://aic-data.ledo.io.vn/Videos_L27_a.zip",
                # "https://aic-data.ledo.io.vn/Videos_L28_a.zip",
                # "https://aic-data.ledo.io.vn/Videos_L29_a.zip",

                # "https://aic-data.ledo.io.vn/Videos_L30_a.zip",
    ]
    
    # Folder đích
    destination = r"D:\KHTN2023\data_aic"
    
    # Chọn cách tải:
    # Cách 1: Tải tuần tự (an toàn hơn)
    download_multiple_files(urls_to_download, destination)
    
    # Cách 2: Tải song song (nhanh hơn, bỏ comment để dùng)
    # download_multiple_files_parallel(urls_to_download, destination, max_workers=3)