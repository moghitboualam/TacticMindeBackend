package com.tactimind.dto;

import lombok.Builder;
import lombok.Data;

@Data
@Builder
public class PlayerDTO {
    private Long id;
    private String name;
    private String position;
    private Integer rating;
    private Double x;
    private Double y;
    private Boolean locked;
    private Integer synergy;
    private String club;
    private Integer age;
    private String nationality;
}
