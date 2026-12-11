# Korean ASR sample files

Source: https://huggingface.co/datasets/Bingsu/zeroth-korean
License: CC BY 4.0

- ko_zeroth_01.wav: 10.93s, text: 지난해 삼 월 김 전 장관의 동료인 장동련 홍익대 교수가 민간 자문단장으로 위촉되면서 본격적인 공모와 개발 작업에 들어갔다
- ko_zeroth_02.wav: 11.07s, text: 또한 박 전 대통령 측은 앞으로 검찰 수사와 관련해 수사 내용에 대한 입장뿐 아니라 변호인단의 활동 상황 등도 소상하게 공개한다는 방침이다
- ko_zeroth_03.wav: 8.12s, text: 만약 박근혜 대통령이 정말로 손을 내밀면 안철수 대표와 국민의당은 어떤 선택을 할까요
- ko_zeroth_04.wav: 12.85s, text: 육십 사 년 초임검사로 임관한 김 전 실장은 십 년 후인 칠십 사 년 사 월 중앙정보부장 법률보좌관으로 파견됐고 같은 해 구 월 대공수사국장이 됐다
- ko_zeroth_05.wav: 8.27s, text: 세계 보건 기구의 노화 및 보건 프로그램의 팀장인 알렉상드르 칼라슈는 다음과 같이 말합니다
- ko_zeroth_01_padded.wav: ~14.93s (앞 2.0초 무음 + ko_zeroth_01 + 뒤 2.0초 무음 — 발화 시작 감지 & 1.0초 무음 자동 확정 테스트용)
- ko_multi_turn_padded.wav: ~21.89s (앞 2.0초 무음 + ko_zeroth_03 + 중간 1.5초 무음 + ko_zeroth_05 + 뒤 2.0초 무음 — 연속 2문장 자동 확정 테스트용)
