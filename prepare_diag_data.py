"""
FarmPAGO - 온실 환경 진단(이상 탐지)용 추가 작물 데이터 정리: 딸기, 파프리카
원본: 팀 공유 '복합지표_{작물}_202512.csv' (스마트팜 농가 시간별 온실 안 센서 기록, 농가 아이디 PF_...)
  - 온실 안 센서(내부온도·습도·CO2)만 있고 바깥 기상이 없으므로 '내일 예보'에는 쓰지 않고 '지금 환경 진단'에만 쓴다.

정제 규칙 (범위 밖 값 = 센서 오류·빈칸 표시로 보고 그 시간을 뺀다. 값을 채워 넣지 않음)
  - 내부온도 2~50℃   (경기도 실측 데이터 최솟값 2.0℃, 0.0·1.0이 '센서 없음' 표시로 반복됨)
  - 내부습도 10~100%  (0.0·1.0 반복값 제외)
  - 내부CO2  150~5000ppm (바깥 공기가 약 400ppm이라 150 미만은 불가능, 32767은 센서 오류 최댓값)

실행: python prepare_diag_data.py "복합지표 CSV가 있는 폴더"
결과: data/diag_extra.csv
"""
import os
import sys
import pandas as pd

SRC_DIR = sys.argv[1] if len(sys.argv) > 1 else '.'
OUT = 'data/diag_extra.csv'
CROPS = ['딸기', '파프리카']
VALID = {'내부온도': (2, 50), '내부습도': (10, 100), '내부CO2': (150, 5000)}
RENAME = {'내부온도': '온도_내부', '내부습도': '상대습도_내부', '내부CO2': '잔존CO2'}  # 기존 진단 모델과 같은 열 이름

parts = []
for crop in CROPS:
    d = pd.read_csv(os.path.join(SRC_DIR, f'복합지표_{crop}_202512.csv'), encoding='cp949',
                    usecols=['농가아이디', '일차', '시간', '주야간', '내부온도', '내부습도', '내부CO2'])
    n0 = len(d)
    ok = pd.Series(True, index=d.index)
    for col, (lo, hi) in VALID.items():
        bad = ~d[col].between(lo, hi)
        print(f'[{crop}] {col}: 범위({lo}~{hi}) 밖 {bad.sum():,}건')
        ok &= ~bad
    d = d[ok].rename(columns={'농가아이디': '농가', **RENAME})
    d.insert(0, '품목', crop)
    print(f'[{crop}] {n0:,}행 → 세 값이 모두 정상인 {len(d):,}행, 농가 {d["농가"].nunique()}곳\n')
    parts.append(d)

pd.concat(parts, ignore_index=True).to_csv(OUT, index=False, encoding='utf-8-sig')
print('저장:', OUT)
