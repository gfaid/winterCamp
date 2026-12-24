# 시작하는 방법 (1차 개발을 처음 시작할 때의 기록)

1차 개발은 구현이 끝났다. 시험하려면 아래의 “테스트하는 방법”으로 간다.

1. 이 폴더에서 Claude Code를 실행한다. (터미널에서 폴더로 이동한 뒤 `claude`)
2. 아래 내용을 그대로 붙여넣는다.

```
CLAUDE.md와 docs/기획서_1차.md를 읽고 1차 개발을 진행해줘.

먼저 구현 계획과, 기획서에서 모호하거나 서로 맞지 않는 부분을 정리해서 보여줘. 내가 확인하면 아래 순서로 구현해줘.

1. 마커 인식: tests/fixtures의 이미지로 층과 칸이 정답과 같은지 확인
2. 대여-반납 판정: 기획서 2.3의 상태 변화
3. DB 연동과 재고 계산, 재시작 시 선반과 DB 비교
4. 웹캠으로 실행하는 프로그램과 인쇄용 마커 생성 스크립트
5. 기획서 2.6의 시나리오 전체 테스트

단계마다 테스트를 실행해서 결과를 보여주고, 다음 단계로 넘어가줘.
```

---

# 테스트하는 방법 (1차 개발 완료 시점, 2026-12-23)

> 2026-12-24부터 기본 인식 방식은 형태 인식이고 계산기, 마우스, 키보드 3종을 센다. 책받침은 사진을 다시 모을 때까지 형태 방식에서만 보류했다. 모델 학습과 물품 종류·개수 조정은 `docs/형태인식_안내.md`를 본다.
> 형태 인식 모델이 아직 없으므로 6장의 실물 시험은 `--method marker`를 붙여 마커 방식으로 한다.

위의 "시작하는 방법"은 1차 개발을 처음 시작할 때 쓴 내용이고, 그 5단계는 모두 구현되어 있다.
구현된 결과를 시험만 하려면 아래를 순서대로 따라 한다. 모든 명령은 이 폴더에서 연 PowerShell에서 실행한다.

## 1. 준비 (처음 한 번)

Python 3.11 이상이 필요하다. `.venv` 폴더는 다른 위치로 복사하면 쓸 수 없으므로, 폴더를 복사했다면 새로 만든다.
폴더 경로에는 한글을 쓰지 않는 것이 안전하다.

```powershell
py -m venv .venv
```
```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

시험에 쓴 버전은 Python 3.14.6, opencv-contrib-python 5.1.0.95, numpy 2.5.5, pillow 13.0.0, pytest 9.2.0이다.
나중에 새 버전에서 문제가 생기면 이 버전으로 설치한다.

```powershell
.venv\Scripts\python -m pip install opencv-contrib-python==5.1.0.95 numpy==2.5.5 pillow==13.0.0 pytest==9.2.0
```

## 2. 자동 테스트

```powershell
.venv\Scripts\python -m pytest
```

`199 passed`가 나오면 정상이다(node가 없으면 `193 passed, 6 skipped`). 5초와 15초 설정을 모두 시험하지만, 가상의 시각을 쓰므로 실제로 기다리지 않는다.

단계별로 나눠서 볼 수도 있다.

| 단계 | 명령 |
|---|---|
| 마커 인식 (층과 칸이 정답과 같은지) | `.venv\Scripts\python -m pytest tests/test_recognition.py` |
| 대여·반납 판정 | `.venv\Scripts\python -m pytest tests/test_judge.py` |
| DB와 재고, 재시작, 링크 | `.venv\Scripts\python -m pytest tests/test_storage.py` |
| 실행 프로그램과 인쇄용 마커 | `.venv\Scripts\python -m pytest tests/test_app.py` |
| 기획서 2.6의 시나리오 | `.venv\Scripts\python -m pytest tests/test_scenarios.py` |
| 가상 카메라 | `.venv\Scripts\python -m pytest tests/test_simulator.py` |
| 형태 인식과 종류별 수량 | `.venv\Scripts\python -m pytest tests/test_shape.py` |
| 물품 종류 수와 개수 조정 | `.venv\Scripts\python -m pytest tests/test_kinds.py` |
| 공개 사진 정리와 학습 데이터 나누기 | `.venv\Scripts\python -m pytest tests/test_training.py` |

## 3. 시연 영상 만들기 (자동)

```powershell
.venv\Scripts\python -m shared_shelf simulate --demo
```

시나리오 10개가 차례로 진행되고, 모두 `통과`로 나오면 정상이다. 1분 안팎이 걸린다.
결과 영상은 `videos\simulator_demo.mp4`(1분 38초)이고, 다시 실행하면 덮어쓴다.
가상 카메라는 물품 그림이 4종 16개로 정해져 있어 `config.toml` 대신 `config.default.toml`을 쓴다.

## 4. 가상 카메라를 직접 조작하기

```powershell
.venv\Scripts\python -m shared_shelf simulate
```

- 15초 기준으로 시험하려면 뒤에 `--profile operation`을 붙인다. 아래 표의 5초가 15초로 바뀐다.
- 조작 과정을 녹화하려면 뒤에 `--video videos\my_test.mp4`를 붙인다.
- 물품은 마우스로 끌어 옮긴다. 끝낼 때는 `q`를 누르거나 창을 닫는다.
- 실행할 때마다 빈 DB(`data\simulator.db`)로 새로 시작한다.

창이 열리면 물품 16개가 등록될 때까지 5초쯤 기다린 뒤, 순서대로 진행한다. 앞 단계의 결과를 이어서 쓴다.

| 번호 | 할 일 | 기대 결과 |
|---|---|---|
| 1 | 키보드#13(4층 2번 칸)을 선반 밖으로 끌어 놓는다 | 5초 뒤 대여. 키보드 보관 3, 대여 1 |
| 2 | 키보드#13을 원래 칸에 놓는다 | 5초 뒤 반납. 키보드 보관 4 |
| 3 | `1`을 눌러 손으로 마우스들을 가렸다가, 5초 전에 `1`을 다시 누른다 | 대기 시간이 사라지고 대여로 기록되지 않음 |
| 4 | 키보드#13을 꺼내 대여시킨 뒤, 원래 칸에 놓았다가 5초 전에 다시 꺼낸다 | 반납되지 않고 대여 유지 |
| 5 | 마우스#8(3층 1번 칸)을 비어 있는 4층 2번 칸에 놓는다 | 1초 뒤 예외 배열에 마우스#8, 4층 2번 노드에 `!` 표시 |
| 6 | 마우스#8을 3층 1번 칸으로 옮긴다 | 1초 뒤 예외 해제 |
| 7 | 키보드#13을 반납한 뒤, 마우스#8을 4층의 키보드 사이에 놓는다 | 4층 노드 4개는 그대로, 예외 배열에 마우스#8(초과) |
| 8 | 전자계산기#0(1층 1번 칸)을 3층 1번 칸에 놓았다가 제자리로 옮긴다 | 예외가 2개가 됐다가 마우스#8의 노드만 남음 |
| 9 | `3`을 눌러 카메라를 6초 넘게 끊었다가 다시 누른다. `2`(모서리 마커 가리기)도 똑같이 한다 | 판정이 멈추고 대여로 기록되지 않음 |
| 10 | `4`로 시스템을 끄고 키보드#13을 꺼낸 뒤, `4`로 다시 켠다 | 5초 뒤 대여, 시각에 `추정` 표시 |

`5`를 누르면 모든 물품이 처음 위치로 돌아간다.

## 4-1. 테스트 화면 (사진·영상을 올려 형태 인식 확인)

인식과 판정을 브라우저 안에서 하는 화면이다. 자세한 내용은 `docs/테스트화면_안내.md`에 있다.

```bat
python -m shared_shelf web
```

브라우저에서 `http://localhost:8000`을 열고 사진이나 영상을 올린다. 올린 파일은 브라우저를 떠나지 않고 저장되지 않는다.
`models` 폴더에 `shelf.onnx`가 있으면 그 모델을, 없으면 저장소에 올려 둔 모델을 쓴다.
같은 화면이 GitHub Pages(`https://gfaid.github.io/winterCamp/`)에도 있다.

## 5. 연결 리스트의 링크 확인

조작 창과 영상의 아래쪽에서 노드의 왼쪽 숫자는 노드 번호, 오른쪽의 `→숫자`는 DB에 저장된 다음 노드(`next_id`)다.

- 1~4번 배열(층 목록): 물품을 꺼내도 노드와 링크는 그대로이고 내용만 빈다. 키보드#13을 꺼내면 14번 노드는 비지만 `→15`가 남는다.
- 5번 배열(예외 배열): 예외가 정리되면 노드가 빠지고 앞뒤 노드가 다시 이어진다.

DB 파일을 직접 읽어 확인하는 테스트만 실행하려면 다음과 같이 한다.

```powershell
.venv\Scripts\python -m pytest tests/test_storage.py -k 링크 -v
```

`2 passed`가 나오면 정상이다.

## 6. 실물 시험 (아직 하지 않음)

위의 시험은 모두 가상 이미지를 쓴 것이므로, 통과해도 실제 카메라의 정확도(N1-01, 95%)를 확인한 것은 아니다.
웹캠과 선반이 준비되면 아래 순서로 시험한다.

| 순서 | 명령 | 내용 |
|---|---|---|
| 1 | `.venv\Scripts\python -m shared_shelf markers` | 인쇄용 마커를 `markers` 폴더에 만든다. 실제 크기(100%)로 인쇄한다 |
| 2 | `.venv\Scripts\python -m shared_shelf measure --method marker` | 물품을 모두 제자리에 두고 프레임 기준 정확도를 잰다 |
| 3 | `.venv\Scripts\python -m shared_shelf run --show --method marker` | 웹캠으로 대여와 반납을 판정한다. 끝낼 때는 `q` |
| 4 | `.venv\Scripts\python -m shared_shelf status --method marker` | 실제 DB(`data\shelf.db`)의 재고와 선반 상태를 본다 |

기준 시간, 카메라 번호 같은 값은 `config.toml`에서 바꾼다. 실제 카메라의 영상은 저장하지 않는다.
