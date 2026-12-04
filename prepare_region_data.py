"""
FarmPAGO/Farm'ACO - 전국 지역·작물 센서 원본(Region_Crop_Sensor_Data)에서 필요한 부분만 뽑기
원본은 용량이 커서(4개 합계 약 11GB) 프로젝트에 넣지 않고, 이 스크립트로 정리한 작은 CSV만 data/에 둔다.

원본 형식 (긴 형식: 한 줄 = 센서 값 1개)
  item_nm(작물) · msrmt_dt(날짜) · hr(시) · addr_nm1(시도) · addr_nm2(시군) · cd_nm1(분류) · cd_nm2(센서 항목) · snsr_mrslt(값)

뽑는 것
  - 작물: 딸기, 토마토, 파프리카, 오이, 방울토마토
  - 센서: 외부온도, 외부일사량, 외부풍속, 내부온도 (온도 예측 모델 입력·정답과 같은 항목)
  - 같은 작물·시군·날짜·시각에 값이 여러 개면 평균 (원본에 농가 번호가 없어 농가를 구분할 수 없음)
  - 불가능한 값(센서 오류)은 빈칸 처리 후, 4개 항목이 모두 있는 시간만 남김 (빈칸을 지어내지 않음)

실행: python prepare_region_data.py "원본 CSV 경로"
결과: data/region_2025_winter.csv
"""
import sys
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else r'C:\Users\EZ\Desktop\Region_Crop_Sensor_Data\2025 로우데이터\2025 로우데이터.csv'
OUT = 'data/region_2025_winter.csv'
CROPS = ['딸기', '토마토', '파프리카', '오이', '방울토마토']
SENSORS = {'외부온도': '외부온도', '외부일사량': '일사량_외부', '외부풍속': '풍속_외부', '내부온도': '온도_내부'}
# 물리적으로 가능한 범위 (tools.py 입력 검사 범위와 같은 기준) → 밖이면 센서 오류로 보고 버림
VALID = {'외부온도': (-30, 50), '일사량_외부': (0, 1500), '풍속_외부': (0, 40), '온도_내부': (-10, 60)}

# 1. 큰 파일을 200만 줄씩 나눠 읽으며 필요한 작물·센서만 남김
parts, total = [], 0
for chunk in pd.read_csv(SRC, encoding='utf-8-sig', chunksize=2_000_000):
    total += len(chunk)
    chunk = chunk[chunk['item_nm'].isin(CROPS) & chunk['cd_nm2'].isin(SENSORS)]
    parts.append(chunk[['item_nm', 'addr_nm1', 'addr_nm2', 'msrmt_dt', 'hr', 'cd_nm2', 'snsr_mrslt']])
long = pd.concat(parts, ignore_index=True)
print(f'원본 {total:,}줄 → 작물·센서 선택 후 {len(long):,}줄')

# 2. 긴 형식 → 넓은 형식 (한 줄 = 작물·시군·날짜·시각, 열 = 센서 4개)
long['cd_nm2'] = long['cd_nm2'].map(SENSORS)
key = ['item_nm', 'addr_nm1', 'addr_nm2', 'msrmt_dt', 'hr']
dup = long.groupby(key + ['cd_nm2']).size()
print(f'같은 작물·시군·시각에 값이 2개 이상인 경우: {(dup > 1).mean() * 100:.1f}% (여러 농가 → 평균)')
wide = long.pivot_table(index=key, columns='cd_nm2', values='snsr_mrslt', aggfunc='mean').reset_index()

# 3. 불가능한 값 제거 → 4개 항목이 모두 있는 시간만 남김
before = len(wide)
for col, (lo, hi) in VALID.items():
    bad = ~wide[col].between(lo, hi) & wide[col].notna()
    print(f'  {col}: 범위({lo}~{hi}) 밖 {bad.sum():,}건 제거')
    wide.loc[bad, col] = None
wide = wide.dropna(subset=list(VALID)).rename(columns={'item_nm': '품목', 'addr_nm1': '시도', 'addr_nm2': '시군',
                                                       'msrmt_dt': '날짜', 'hr': '시'})
print(f'넓은 형식 {before:,}줄 → 4개 항목이 모두 있는 {len(wide):,}줄')

wide.to_csv(OUT, index=False, encoding='utf-8-sig')
print('저장:', OUT)
