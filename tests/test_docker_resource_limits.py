from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def test_worker_services_have_resource_limits():
    compose = (ROOT / 'docker-compose.yml').read_text(encoding='utf-8')

    expected = {
        'api': ('POLYKLINE_API_CPUS', 'POLYKLINE_API_MEMORY'),
        'data-worker': ('POLYKLINE_DATA_WORKER_CPUS', 'POLYKLINE_DATA_WORKER_MEMORY'),
        'trainer': ('POLYKLINE_TRAINER_CPUS', 'POLYKLINE_TRAINER_MEMORY'),
        'predictor': ('POLYKLINE_PREDICTOR_CPUS', 'POLYKLINE_PREDICTOR_MEMORY'),
    }
    for service, (cpu_var, mem_var) in expected.items():
        match = re.search(rf'^  {re.escape(service)}:\n(?P<body>.*?)(?=^  [\w-]+:\n|\Z)', compose, re.M | re.S)
        assert match, f'missing service {service}'
        service_block = match.group('body')
        assert f'cpus: "${{{cpu_var}:-' in service_block
        assert f'mem_limit: "${{{mem_var}:-' in service_block


def test_env_example_documents_resource_limits_and_lightgbm_jobs():
    env_example = (ROOT / '.env.example').read_text(encoding='utf-8')

    for name in [
        'POLYKLINE_API_CPUS',
        'POLYKLINE_API_MEMORY',
        'POLYKLINE_DATA_WORKER_CPUS',
        'POLYKLINE_DATA_WORKER_MEMORY',
        'POLYKLINE_TRAINER_CPUS',
        'POLYKLINE_TRAINER_MEMORY',
        'POLYKLINE_PREDICTOR_CPUS',
        'POLYKLINE_PREDICTOR_MEMORY',
    ]:
        assert f'{name}=' in env_example
    assert 'POLYKLINE_LIGHTGBM_N_JOBS=1' in env_example
