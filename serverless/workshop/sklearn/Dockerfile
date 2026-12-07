FROM public.ecr.aws/lambda/python:3.12


RUN pip install uv

COPY pyproject.toml uv.lock ./
RUN uv pip install --system -r <(uv export --format requirements-txt)

COPY model.bin lambda_function.py ./

CMD ["lambda_function.lambda_handler"]