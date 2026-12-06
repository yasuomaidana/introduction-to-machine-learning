from dataclasses import dataclass

from langchain_ollama import ChatOllama

@dataclass
class LLMConfig:
    model_id: str
    temperature: float|int | None
    num_predict: int | None


def initialize_model(config: LLMConfig) -> ChatOllama:
    # Max tokens are not used in this chatOllama
    # parameters = {
    #     GenParams.MAX_NEW_TOKENS: 256, -> num_predict
    #     GenParams.TEMPERATURE: 0.5,
    # }
    # project_id = "skills-network"
    # watsonx_llm = WatsonxLLM(
    #     model_id=model_id,
    #     url="https://us-south.ml.cloud.ibm.com",
    #     project_id=project_id,
    #     params=parameters
    # )

    return ChatOllama(
        model=config.model_id,
        validate_model_on_init=True,
        temperature=config.temperature,
        num_predict=config.num_predict,
        reasoning=False
        # other params ...
    )
