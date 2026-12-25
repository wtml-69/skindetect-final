# SkinDetect 七類皮膚病灶分類

輸入一張皮膚病灶影像，由五個深度學習模型分別預測，再把機率平均，輸出七類的分數。
本 repo 是「基於深度學習之多源異質皮膚影像分類模型研究」專題的精簡版，只保留最終五個模型與集成模型用到的程式。

> 本專題僅供學術研究與展示，分數不代表患病機率，不能取代醫師診斷。

![集成模型的推論流程](4_報告/圖片/推論流程.png)

## 可以辨識的七類

| 代號 | 類別 | 代號 | 類別 |
|---|---|---|---|
| AKIEC | 光化性角化症與表皮內癌 | NV | 黑色素細胞痣 |
| BCC | 基底細胞癌 | VASC | 血管性病灶 |
| BKL | 良性角化病灶 | MEL | 黑色素瘤 |
| DF | 皮膚纖維瘤 | | |

## 資料夾

| 資料夾 | 內容 | GitHub | Google Drive |
|---|---|:-:|:-:|
| `1_資料集` | 標籤與說明；影像共 16,772 張 | 標籤、說明 | 影像壓縮檔 |
| `2_模型權重` | 五個模型訓練好的權重 | 說明 | 權重檔 |
| `3_程式` | 五個模型、一個集成模型、共用模組 | ✓ | |
| `4_報告` | 報告、簡報、海報、DM（PDF），以及推論流程圖、混淆矩陣 | ✓ | |

影像約 9.1 GB，最大的權重檔也超過 GitHub 單檔 100 MiB 的上限，所以這兩項放在 Google Drive。
程式會從自己的位置尋找資料與權重，**請不要更改四個資料夾的名稱與相對位置**。

## 從安裝到訓練（Windows）

請開啟命令提示字元（CMD），依序執行以下指令。只想預測影像時，做到步驟 6 即可。

| | 只做預測 | 重新訓練 |
|---|---|---|
| 顯示卡 | 不需要，CPU 也可以 | NVIDIA，建議 8 GB 以上（訓練最多約用 6.1 GB） |
| 硬碟空間 | 約 10 GB | 約 30 GB |

**步驟 1｜安裝 Python 3.12**

下載 [Python 3.12.10](https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe) 並安裝，勾選「Add python.exe to PATH」。請不要用 3.13 以上，`numpy 1.26.4` 沒有對應的安裝檔。

**步驟 2｜下載程式**

```bat
git clone https://github.com/wtml-69/skindetect-final.git
cd skindetect-final
```

沒有 [Git](https://git-scm.com/) 時，按本頁上方的 **Code → Download ZIP**，解壓縮後在該資料夾開啟 CMD。

**步驟 3｜建立虛擬環境**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
```

成功後，命令列最前面會出現 `(.venv)`。找不到 `py` 指令時，第一行改用 `python -m venv .venv`，並先用 `python --version` 確認是 3.12。之後每次重新開啟 CMD，都要先進入本資料夾再執行第二行。

**步驟 4｜安裝 PyTorch（一定要在步驟 5 之前）**

有 NVIDIA 顯示卡（RTX 20、30、40、50 系列都用這一行）：

```bat
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

RTX 50 系列一定要用 PyTorch 2.7 以上，並搭配 CUDA 12.8 以上的版本。**請不要把 `cu128` 改成 `cu126` 或更舊的版本**，否則無法在 50 系列上運算。本專題就是用上面這個組合在 RTX 5070 上訓練。
只有 GTX 10 系列等較舊的顯示卡，才需要把 `cu128` 改成 `cu126`。

沒有 NVIDIA 顯示卡，只做預測：

```bat
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
```

**步驟 5｜安裝其他套件，並確認顯示卡**

```bat
python -m pip install -r 3_程式\requirements.txt
python -c "import torch; x = torch.rand(999, 999, device='cuda'); print((x @ x).mean().item() > 0, torch.__version__, torch.cuda.get_device_name())"
```

第二行會實際在顯示卡上運算一次，看到類似 `True 2.11.0+cu128 NVIDIA GeForce RTX 5070` 才能開始訓練。出現錯誤時請看下方的常見問題；只用 CPU 預測的人不用執行第二行。

**步驟 6｜下載權重（298 MB）並試跑**

```bat
python -m gdown "https://drive.google.com/drive/folders/1901d7QcpiH4L4xYbsFH_nzb7sbyDvjaO" -O 2_模型權重 --continue
cd 3_程式
python 6_集成模型.py predict C:\圖片\test.jpg
cd ..
```

把 `C:\圖片\test.jpg` 換成自己的影像。看到七類百分比，就代表安裝完成：

```text
AKIEC  97.44%
BKL    1.79%
MEL    0.54%
…
```

**步驟 7｜下載資料集（9.1 GB）並解壓縮**

```bat
python -m gdown "https://drive.google.com/drive/folders/1ETFYVcYJX7B0OGxD_Bw91oISWPyQsdY6" -O 1_資料集 --continue
cd 1_資料集
for %f in (*.zip) do tar -xf %f
cd ..
```

完成後，`1_資料集` 裡會有 `train`、`validation`、`test` 三個資料夾。下載中斷時，重新執行第一行就會接續。

**步驟 8｜開始訓練**

```bat
cd 3_程式
python 1_EfficientNet-B3_300.py train --seed 1
```

其他模型只要換檔名。第一次執行會自動下載 ImageNet 預訓練權重，不需要先做步驟 6。每輪結束會顯示 loss，有評估的輪次另外顯示驗證 BA。
最佳權重存在 `3_程式\訓練結果\<程式名稱>_seed1\best.pth`，不會覆蓋下載的權重。訓練中途停止時，需要重新開始。

**步驟 9｜評估**

```bat
python 1_EfficientNet-B3_300.py eval --weights 訓練結果\1_EfficientNet-B3_300_seed1\best.pth
python 6_集成模型.py eval
```

第一行評估自己訓練的權重，第二行評估步驟 6 下載的五個權重。集成評估在 RTX 5070 上約需 8.5 分鐘，每個模型執行期間不會顯示進度。`eval` 預設使用測試集，加上 `--split validation` 可改用驗證集。
要讓集成模型使用自己訓練的權重，把五個 `best.pth` 改成對應的程式名稱（例如 `1_EfficientNet-B3_300.pth`），再放進 `2_模型權重`。

## 套件

| 套件 | 版本 | 用途 |
|---|---|---|
| torch、torchvision | 2.11.0、0.26.0 | 訓練、推論、影像增強、DenseNet121 |
| efficientnet-pytorch | 0.7.1 | EfficientNet-B3、B4 |
| timm | 1.0.30 | ConvNeXt V2-Tiny |
| numpy、Pillow | 1.26.4、10.4.0 | 數值計算、讀取影像 |
| gdown | 6.2 以上 | 從 Google Drive 下載 |

## 常見問題

- **`sm_120 is not compatible with the current PyTorch installation` 或 `no kernel image is available`**：PyTorch 版本不支援這張顯示卡，常見於 RTX 50 系列裝到舊版或 `cu126`。執行 `python -m pip uninstall -y torch torchvision`，再重做步驟 4。
- **`Torch not compiled with CUDA enabled`**：裝到 CPU 版，解法同上。
- **`Found no NVIDIA driver`、`No CUDA GPUs are available` 或驅動程式 `too old`**：到 [NVIDIA 官網](https://www.nvidia.com/Download/index.aspx) 更新驅動程式，重新開機後執行 `nvidia-smi` 確認看得到顯示卡。
- **`CUDA out of memory`**：關閉其他使用顯示卡的程式後再試。
- **「找不到：…」**：程式會列出缺少的檔案，請確認權重或影像放在對應的資料夾。
- **第一次訓練 ConvNeXt V2-Tiny 時出現 Hugging Face 警告**：可以忽略，不影響訓練。
- **Google Drive 顯示太多人下載**：通常 24 小時內會恢復。

## 模型與成績

| 程式 | 模型 | 輸入大小 | 訓練時間 | 測試集 BA |
|---|---|:-:|:-:|:-:|
| `1_EfficientNet-B3_300.py` | EfficientNet-B3 | 300 | 約 1.9 小時 | 70.91% |
| `2_EfficientNet-B3_380.py` | EfficientNet-B3 | 380 | 約 1.9 小時 | 70.20% |
| `3_EfficientNet-B4_380.py` | EfficientNet-B4 | 380 | 約 2.2 小時 | 72.84% |
| `4_ConvNeXtV2-Tiny_384.py` | ConvNeXt V2-Tiny | 384 | 約 2.6 小時 | 71.29% |
| `5_DenseNet121_380.py` | DenseNet121 | 380 | 約 1.5 小時 | 71.01% |
| `6_集成模型.py` | 五個模型等權平均 | | | **73.88%** |

BA（平衡準確率）是七類召回率的平均，測試集共 2,402 張。表中是所附權重（第一組，seed 1）的成績；報告中的 74.39% 是三組集成的平均。
訓練時間是在 RTX 5070（12 GB）上訓練 50 輪的實際紀錄。重新訓練的成績會有小幅差異。
下圖為三組平均的混淆矩陣，列是真實類別，欄是預測類別，數字為百分比。

<img src="4_報告/圖片/混淆矩陣.png" alt="集成模型於測試集的混淆矩陣" width="560">

共用模組只有兩個檔案：`data.py` 負責讀取影像與前處理，`engine.py` 負責訓練、評估與預測。

## 研究限制

1. **只辨識七類**：不判斷正常皮膚，也不處理七類以外的病灶。遇到其他疾病的照片，仍會輸出七類之一。
2. **沒有外部驗證**：訓練與測試影像來自相同的公開資料集，還不能確定換到其他醫院、設備或族群時的表現。
3. **成績可能偏高**：測試集使用過兩次，集成模型是在看過第二次測試結果後才選定，需要用新資料再確認。
4. **少數類樣本少**：測試集的 DF 只有 24 張、VASC 只有 25 張，錯判一張就會讓該類召回率變動約 4%。以三組平均來看，集成模型的 DF 召回率為 45.83%，低於 EfficientNet-B3（輸入 300）的 55.56%。
5. **只使用影像**：沒有加入年齡、部位或病史。手機照片只來自 PAD-UFES-20，也沒有用一般近照或遠拍照片訓練。

## 未來展望

### 集成模型的效益與成本

各模型的 BA 相近，集成的成本又比較高，為什麼還要用集成？

我們參考 [ISIC 2019 冠軍隊伍](https://doi.org/10.1016/j.mex.2020.100864)結合多個 EfficientNet 的做法，先著手完成集成，當時沒有先評估增加的成本是否值得。完成後與最好的單一模型比較如下：

| 項目 | EfficientNet-B4 | 集成模型 | 差異 |
|---|:-:|:-:|:-:|
| 測試集 BA（三組平均） | 72.57% | 74.39% | +1.82% |
| 訓練時間（一組） | 約 2.2 小時 | 約 10.1 小時 | 約 4.6 倍 |
| 參數量 | 17.6 M | 73.8 M | 約 4.2 倍 |
| 每個視圖的運算量 | 4.4 GMACs | 30.1 GMACs | 約 6.8 倍 |

五個模型的錯誤不完全相同：任取兩個模型，其中一個判錯的影像，約有三分之一另一個能判對，所以平均後三組的 BA 都高於 B4。不過只有三組重複，差距的 95% 信賴區間為 −0.45% 到 +4.08%，還不能確定集成一定較好。另外，三個不同 Seed 的 B4 平均後，BA 為 74.80%，運算量不到目前集成的一半。這是事後觀察，但表示目前的五個模型未必是最划算的組合。

目前的集成也還沒有善用各模型的差異，只是把五個模型的機率等權平均。以測試集三組平均來看，DF 召回率 B4 為 55.6%，ConvNeXt V2-Tiny 只有 33.3%；BKL 則相反，分別是 71.8% 和 79.3%。等權平均後，BKL 為 79.6%，DF 卻只有 45.8%，沒有保留 B4 在 DF 的優勢。

### 後續方向

1. **重新挑選集成成員**：量測每張影像的推論時間與顯示卡記憶體，在驗證集比較不同的成員數量與組合，只保留效益足以抵過成本的模型，再用新資料確認。
2. **依類別調整各模型的權重**：用驗證集找出每個模型較擅長的類別，提高它在該類的權重，不需要重新訓練。
3. **讓各模型加強不同類別**：訓練時提高各模型擅長類別的損失權重或抽樣比例，讓五個模型各有專長，並確認其他類別沒有明顯退步。
4. **把集成壓縮成單一模型**：以[知識蒸餾](https://arxiv.org/abs/1503.02531)讓一個小模型學習集成的輸出，比較能保留多少 BA、節省多少時間。
5. **減少測試視圖**：目前每張影像要做 5 個模型 × 16 個視圖，共 80 次推論，可比較減少視圖後的 BA 與速度。
6. **外部資料驗證**：使用各階段都沒有用過的資料來源，檢驗不同設備與族群的表現。
7. **補充少數類與真實照片**：增加 DF、VASC 的樣本，並加入其他來源的手機近照與遠拍影像。
8. **增加訓練重複次數**：用更多 Seed 判斷約 1% 的差異是否穩定。

## 資料來源與授權

| 資料集 | 用途 | 授權 |
|---|---|---|
| [HAM10000](https://doi.org/10.1038/sdata.2018.161) | 訓練、驗證、測試 | CC BY-NC 4.0 |
| [BCN20000](https://doi.org/10.1038/s41597-024-03387-w) | 訓練、驗證、測試 | CC BY 4.0（ISIC 挑戰賽版本為 CC BY-NC） |
| [PAD-UFES-20](https://doi.org/10.1016/j.dib.2020.106221) | 訓練、驗證、測試 | CC BY 4.0 |
| [DERM12345](https://doi.org/10.1038/s41597-024-04104-3) | 補充訓練集 312 張 | CC BY |

影像經過挑選、統一類別與重新切分，詳見 [資料集說明](1_資料集/資料集說明.md)。
ConvNeXt V2 的 ImageNet 預訓練權重為 CC BY-NC 4.0。整理後的資料集與權重**僅限非商業使用，並須標示上述來源**。
